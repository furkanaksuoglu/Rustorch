//! Backend-owned storage and kernel dispatch.

use crate::TensorError;
use crate::complex::{self, Complex, Complex32, Complex64, Complex128};
use crate::fused::Places;
use crate::half::{Bf16, F16};
use crate::products;
use crate::sparse::Parts;
use crate::threads::{
    Slots, collect, collect_rows, for_matrices, for_rows, get_num_threads, no_output, parts_of,
};
use crate::vecmath;
use std::alloc::{Layout, alloc_zeroed};
use std::fmt;
use std::iter::repeat_n;
use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError, RwLock};

/// A device on which Rustorch can allocate and execute tensors.
///
/// CPU is the first implemented device. New variants will be introduced with
/// their native storage and kernels, after hardware-specific verification.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Device {
    Cpu,
}

impl std::fmt::Display for Device {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Cpu => formatter.write_str("cpu"),
        }
    }
}

/// Element type of a tensor, named after the PyTorch dtype it mirrors.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DType {
    Bool,
    UInt8,
    Int8,
    Int16,
    Int32,
    Int64,
    UInt16,
    UInt32,
    UInt64,
    Float16,
    BFloat16,
    Float32,
    Float64,
    Complex32,
    Complex64,
    Complex128,
}

impl DType {
    pub const ALL: [Self; 16] = [
        Self::Bool,
        Self::UInt8,
        Self::Int8,
        Self::Int16,
        Self::Int32,
        Self::Int64,
        Self::UInt16,
        Self::UInt32,
        Self::UInt64,
        Self::Float16,
        Self::BFloat16,
        Self::Float32,
        Self::Float64,
        Self::Complex32,
        Self::Complex64,
        Self::Complex128,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::Bool => "bool",
            Self::UInt8 => "uint8",
            Self::Int8 => "int8",
            Self::Int16 => "int16",
            Self::Int32 => "int32",
            Self::Int64 => "int64",
            Self::UInt16 => "uint16",
            Self::UInt32 => "uint32",
            Self::UInt64 => "uint64",
            Self::Float16 => "float16",
            Self::BFloat16 => "bfloat16",
            Self::Float32 => "float32",
            Self::Float64 => "float64",
            Self::Complex32 => "complex32",
            Self::Complex64 => "complex64",
            Self::Complex128 => "complex128",
        }
    }

    /// The C++ scalar type name PyTorch uses in kernel error messages.
    pub(crate) fn torch_name(self) -> &'static str {
        match self {
            Self::Bool => "Bool",
            Self::UInt8 => "Byte",
            Self::Int8 => "Char",
            Self::Int16 => "Short",
            Self::Int32 => "Int",
            Self::Int64 => "Long",
            Self::UInt16 => "UInt16",
            Self::UInt32 => "UInt32",
            Self::UInt64 => "UInt64",
            Self::Float16 => "Half",
            Self::BFloat16 => "BFloat16",
            Self::Float32 => "Float",
            Self::Float64 => "Double",
            Self::Complex32 => "ComplexHalf",
            Self::Complex64 => "ComplexFloat",
            Self::Complex128 => "ComplexDouble",
        }
    }

    pub fn is_float(self) -> bool {
        use DType::*;
        matches!(self, Float16 | BFloat16 | Float32 | Float64)
    }

    pub fn is_complex(self) -> bool {
        use DType::*;
        matches!(self, Complex32 | Complex64 | Complex128)
    }

    /// The dtype of the real and the imaginary part, or the dtype itself if it is not complex.
    pub fn real(self) -> Self {
        match self {
            Self::Complex32 => Self::Float16,
            Self::Complex64 => Self::Float32,
            Self::Complex128 => Self::Float64,
            _ => self,
        }
    }

    /// The complex dtype for calculations with this one and complex numbers. None if any does.
    pub fn complex(self) -> Option<Self> {
        match self {
            Self::Float16 | Self::Complex32 => Some(Self::Complex32),
            Self::BFloat16 | Self::Float32 | Self::Complex64 => Some(Self::Complex64),
            Self::Float64 | Self::Complex128 => Some(Self::Complex128),
            _ => None,
        }
    }

    /// The number of bytes of an element.
    pub fn size(self) -> usize {
        match self {
            Self::Bool | Self::UInt8 | Self::Int8 => 1,
            Self::Int16 | Self::UInt16 | Self::Float16 | Self::BFloat16 => 2,
            Self::Int32 | Self::UInt32 | Self::Float32 | Self::Complex32 => 4,
            Self::Int64 | Self::UInt64 | Self::Float64 | Self::Complex64 => 8,
            Self::Complex128 => 16,
        }
    }

    /// The dtype in which operations compute: the small ones have no kernels of their own. Whole
    /// numbers wrap when the result goes back, and floats are rounded once, as in PyTorch.
    pub(crate) fn wide(self) -> Self {
        use DType::*;
        match self {
            Bool | Int64 | Float32 | Float64 | Complex64 | Complex128 => self,
            Float16 | BFloat16 => Float32,
            Complex32 => Complex64,
            _ => Int64,
        }
    }

    /// Whether this is a float of 16 bits, or a complex number made of them.
    pub(crate) fn is_half(self) -> bool {
        matches!(self, Self::Float16 | Self::BFloat16 | Self::Complex32)
    }

    /// PyTorch only stores, converts, sorts and compares these for equality.
    pub(crate) fn is_barebones(self) -> bool {
        matches!(self, Self::UInt16 | Self::UInt32 | Self::UInt64)
    }
}

impl std::fmt::Display for DType {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.name())
    }
}

impl std::str::FromStr for DType {
    type Err = TensorError;

    fn from_str(name: &str) -> Result<Self, TensorError> {
        Self::ALL
            .into_iter()
            .find(|dtype| dtype.name() == name)
            .ok_or_else(|| {
                let names = Self::ALL.map(Self::name).join(", ");
                TensorError(format!(
                    "Unsupported dtype '{name}'; expected one of {names}"
                ))
            })
    }
}

/// The dtype of floats that nobody has given one, an index into `DType::ALL`.
static DEFAULT_DTYPE: AtomicUsize = AtomicUsize::new(DType::Float32 as usize);

/// Like `torch.get_default_dtype`.
pub fn default_dtype() -> DType {
    DType::ALL[DEFAULT_DTYPE.load(Ordering::Relaxed)]
}

/// Like `torch.set_default_dtype`, for all threads.
pub fn set_default_dtype(dtype: DType) -> Result<(), TensorError> {
    if !dtype.is_float() {
        return Err(TensorError(
            "only floating-point types are supported as the default type".into(),
        ));
    }
    DEFAULT_DTYPE.store(dtype as usize, Ordering::Relaxed);
    Ok(())
}

/// Host values of one dtype. Public only inside this private module, so the
/// `Element` trait below cannot be implemented outside the crate.
#[derive(Clone, Debug)]
pub enum CpuData {
    Bool(Vec<bool>),
    UInt8(Vec<u8>),
    Int8(Vec<i8>),
    Int16(Vec<i16>),
    Int32(Vec<i32>),
    Int64(Vec<i64>),
    UInt16(Vec<u16>),
    UInt32(Vec<u32>),
    UInt64(Vec<u64>),
    Float16(Vec<F16>),
    BFloat16(Vec<Bf16>),
    Float32(Vec<f32>),
    Float64(Vec<f64>),
    Complex32(Vec<Complex32>),
    Complex64(Vec<Complex64>),
    Complex128(Vec<Complex128>),
}

/// Call the macro `$then` with the names of all dtypes after its own arguments.
macro_rules! with_dtypes {
    ($then:ident!($($arguments:tt)*)) => {
        $then!(@ $($arguments)*; Bool UInt8 Int8 Int16 Int32 Int64 UInt16 UInt32 UInt64 Float16 BFloat16 Float32 Float64 Complex32 Complex64 Complex128)
    };
}

/// Apply the same expression to the vector of every `CpuData` variant.
macro_rules! each {
    (@ $data:expr, $values:ident => $body:expr; $($dtype:ident)*) => {
        match $data {
            $(CpuData::$dtype($values) => $body,)*
        }
    };
    ($data:expr, $values:ident => $body:expr) => {
        with_dtypes!(each!($data, $values => $body))
    };
}

/// Run an expression with `$type` as the element type of a dtype.
macro_rules! for_dtype {
    ($dtype:expr, $type:ident => $body:expr) => {
        for_dtype!(@ $dtype, $type => $body;
            Bool bool, UInt8 u8, Int8 i8, Int16 i16, Int32 i32, Int64 i64, UInt16 u16, UInt32 u32,
            UInt64 u64, Float16 $crate::half::F16, BFloat16 $crate::half::Bf16, Float32 f32, Float64 f64,
            Complex32 $crate::complex::Complex32, Complex64 $crate::complex::Complex64,
            Complex128 $crate::complex::Complex128)
    };
    (@ $dtype:expr, $type:ident => $body:expr; $($variant:ident $element:ty),*) => {
        match $dtype {
            $($crate::DType::$variant => {
                type $type = $element;
                $body
            })*
        }
    };
}
pub(crate) use for_dtype;

/// A Rust scalar type that can be stored in a tensor.
pub trait Element: Copy + Default + Send + Sync + 'static {
    const DTYPE: DType;
    #[doc(hidden)]
    fn wrap(data: Vec<Self>) -> CpuData;
    #[doc(hidden)]
    fn view(data: &CpuData) -> Option<&[Self]>;
}

/// The bytes of an element in the order of this processor.
pub(crate) trait Bytes<const N: usize>: Element {
    fn to_bytes(self) -> [u8; N];
    fn from_bytes(bytes: [u8; N]) -> Self;
}

macro_rules! bytes {
    ($($type:ty, $size:literal);*) => {$(
        impl Bytes<$size> for $type {
            fn to_bytes(self) -> [u8; $size] {
                self.to_ne_bytes()
            }
            fn from_bytes(bytes: [u8; $size]) -> Self {
                Self::from_ne_bytes(bytes)
            }
        }
    )*};
}

bytes!(u8, 1; i8, 1; i16, 2; u16, 2; i32, 4; u32, 4; f32, 4; i64, 8; u64, 8; f64, 8);

macro_rules! bytes_of_bits {
    ($($type:ty),*) => {$(
        impl Bytes<2> for $type {
            fn to_bytes(self) -> [u8; 2] {
                self.to_bits().to_ne_bytes()
            }
            fn from_bytes(bytes: [u8; 2]) -> Self {
                Self::from_bits(u16::from_ne_bytes(bytes))
            }
        }
    )*};
}

bytes_of_bits!(F16, Bf16);

macro_rules! bytes_of_parts {
    ($($type:ty, $size:literal);*) => {$(
        impl Bytes<$size> for $type {
            fn to_bytes(self) -> [u8; $size] {
                let mut bytes = [0; $size];
                let (re, im) = bytes.split_at_mut($size / 2);
                re.copy_from_slice(&self.re.to_bytes());
                im.copy_from_slice(&self.im.to_bytes());
                bytes
            }
            fn from_bytes(bytes: [u8; $size]) -> Self {
                let part = |start: usize| Bytes::from_bytes(std::array::from_fn(|i| bytes[start + i]));
                Self::new(part(0), part($size / 2))
            }
        }
    )*};
}

bytes_of_parts!(Complex32, 4; Complex64, 8; Complex128, 16);

impl Bytes<1> for bool {
    fn to_bytes(self) -> [u8; 1] {
        [self.into()]
    }
    fn from_bytes([byte]: [u8; 1]) -> Self {
        byte != 0
    }
}

/// PyTorch CPU conversion rules for each source element type.
pub(super) trait Cast: Copy {
    fn to_bool(self) -> bool;
    /// Wraps for whole numbers, and is the nearest possible number for floats.
    fn to_i64(self) -> i64;
    fn to_i32(self) -> i32;
    fn to_u32(self) -> u32;
    fn to_u64(self) -> u64;
    fn to_f32(self) -> f32;
    fn to_f64(self) -> f64;
    /// Real numbers have none.
    fn imaginary(self) -> f64 {
        0.0
    }
}

impl Cast for bool {
    fn to_bool(self) -> bool {
        self
    }
    fn to_i64(self) -> i64 {
        i64::from(self)
    }
    fn to_i32(self) -> i32 {
        i32::from(self)
    }
    fn to_u32(self) -> u32 {
        u32::from(self)
    }
    fn to_u64(self) -> u64 {
        u64::from(self)
    }
    fn to_f32(self) -> f32 {
        f32::from(u8::from(self))
    }
    fn to_f64(self) -> f64 {
        f64::from(u8::from(self))
    }
}

macro_rules! element {
    ($($type:ty => $variant:ident),*) => {$(
        impl Element for $type {
            const DTYPE: DType = DType::$variant;
            fn wrap(data: Vec<Self>) -> CpuData {
                CpuData::$variant(data)
            }
            fn view(data: &CpuData) -> Option<&[Self]> {
                match data {
                    CpuData::$variant(values) => Some(values),
                    _ => None,
                }
            }
        }
    )*};
}

element!(
    bool => Bool, u8 => UInt8, i8 => Int8, i16 => Int16, i32 => Int32, i64 => Int64,
    u16 => UInt16, u32 => UInt32, u64 => UInt64,
    F16 => Float16, Bf16 => BFloat16, f32 => Float32, f64 => Float64,
    Complex32 => Complex32, Complex64 => Complex64, Complex128 => Complex128
);

macro_rules! numeric_cast {
    ($($type:ty),*) => {$(
        impl Cast for $type {
            // NaN and -0.0 follow IEEE comparison: NaN is true, -0.0 is false.
            fn to_bool(self) -> bool {
                self != 0 as $type
            }
            // Integer results truncate toward zero. PyTorch leaves NaN, infinite
            // and out-of-range float-to-int64 conversion undefined; Rust saturates
            // (NaN becomes 0).
            fn to_i64(self) -> i64 {
                self as i64
            }
            fn to_i32(self) -> i32 {
                self as i32
            }
            fn to_u32(self) -> u32 {
                self as u32
            }
            fn to_u64(self) -> u64 {
                self as u64
            }
            // Round to nearest, ties to even; out-of-range float64 becomes infinite.
            fn to_f32(self) -> f32 {
                self as f32
            }
            fn to_f64(self) -> f64 {
                self as f64
            }
        }
    )*};
}

numeric_cast!(u8, i8, i16, i32, i64, u16, u32, u64, f32, f64);

macro_rules! half_cast {
    ($($type:ty),*) => {$(
        impl Cast for $type {
            fn to_bool(self) -> bool {
                self.to_f32().to_bool()
            }
            fn to_i64(self) -> i64 {
                self.to_f32() as i64
            }
            fn to_i32(self) -> i32 {
                self.to_f32() as i32
            }
            fn to_u32(self) -> u32 {
                self.to_f32() as u32
            }
            fn to_u64(self) -> u64 {
                self.to_f32() as u64
            }
            fn to_f32(self) -> f32 {
                self.to_f32()
            }
            fn to_f64(self) -> f64 {
                self.to_f32().into()
            }
        }
    )*};
}

half_cast!(F16, Bf16);

/// Only `imaginary` reads the second part: `Storage::cast` refuses to lose it.
macro_rules! complex_cast {
    ($($type:ty),*) => {$(
        impl Cast for $type {
            fn to_bool(self) -> bool {
                self.re.to_bool() | self.im.to_bool()
            }
            fn to_i64(self) -> i64 {
                Cast::to_i64(self.re)
            }
            fn to_i32(self) -> i32 {
                Cast::to_i32(self.re)
            }
            fn to_u32(self) -> u32 {
                Cast::to_u32(self.re)
            }
            fn to_u64(self) -> u64 {
                Cast::to_u64(self.re)
            }
            fn to_f32(self) -> f32 {
                Cast::to_f32(self.re)
            }
            fn to_f64(self) -> f64 {
                Cast::to_f64(self.re)
            }
            fn imaginary(self) -> f64 {
                Cast::to_f64(self.im)
            }
        }
    )*};
}

complex_cast!(Complex32, Complex64, Complex128);

/// How many elements are worth another thread: for operations as cheap as an addition, and for
/// those like `exp` that take several times longer.
pub(super) const CHEAP: usize = 32_768;
pub(super) const COSTLY: usize = 4_096;
/// The same for sums and extremes, which only read.
const REDUCED: usize = 65_536;
/// How many multiplications of a matrix product are worth another thread.
pub(super) const PRODUCTS: usize = 65_536;

pub(super) fn convert<S: Element, T: Element>(
    input: &[S],
    grain: usize,
    convert: impl Fn(S) -> T + Copy + Sync,
) -> Result<Vec<T>, TensorError> {
    collect(input.len(), grain, |range| {
        input[range].iter().map(move |&value| convert(value))
    })
}

/// Whether `test` holds for all values. Without stopping early, for vector instructions.
pub(super) fn all<T: Sync>(
    values: &[T],
    test: impl Fn(&T) -> bool + Sync,
) -> Result<bool, TensorError> {
    let blocks = collect(values.len().div_ceil(COSTLY), 8, |range| {
        range.map(|block| {
            let values = values[block * COSTLY..].iter().take(COSTLY);
            values.fold(true, |all, value| all & test(value))
        })
    })?;
    Ok(!blocks.contains(&false))
}

/// `convert` for a type that is not an element.
fn convert_all<S: Copy + Sync, T: Element>(
    input: &[S],
    grain: usize,
    convert: impl Fn(S) -> T + Copy + Sync,
) -> Result<Vec<T>, TensorError> {
    collect(input.len(), grain, |range| {
        input[range].iter().map(move |&value| convert(value))
    })
}

pub(super) fn zip_map<S: Element, T: Element>(
    left: &[S],
    right: &[S],
    grain: usize,
    function: impl Fn(S, S) -> T + Copy + Sync,
) -> Result<Vec<T>, TensorError> {
    collect(left.len().min(right.len()), grain, |range| {
        let pairs = left[range.clone()].iter().zip(&right[range]);
        pairs.map(move |(&x, &y)| function(x, y))
    })
}

/// `zip_map` where `left` can be a single number for all elements.
fn each_of<T: Element>(
    left: &[T],
    right: &[T],
    grain: usize,
    function: impl Fn(T, T) -> T + Copy + Sync,
) -> Result<Vec<T>, TensorError> {
    match *left {
        [x] => convert(right, grain, move |y| function(x, y)),
        _ => zip_map(left, right, grain, function),
    }
}

fn cast_values<S: Element + Cast>(input: &[S], dtype: DType) -> Result<CpuData, TensorError> {
    Ok(match dtype {
        DType::Bool => CpuData::Bool(convert(input, CHEAP, S::to_bool)?),
        // Like PyTorch, floats go through int64, so that 300.0 and -1.0 wrap.
        DType::UInt8 => CpuData::UInt8(convert(input, CHEAP, |x| x.to_i64() as u8)?),
        DType::Int8 => CpuData::Int8(convert(input, CHEAP, |x| x.to_i64() as i8)?),
        DType::Int16 => CpuData::Int16(convert(input, CHEAP, |x| x.to_i64() as i16)?),
        DType::UInt16 => CpuData::UInt16(convert(input, CHEAP, |x| x.to_i64() as u16)?),
        DType::Int32 => CpuData::Int32(convert(input, CHEAP, S::to_i32)?),
        DType::UInt32 => CpuData::UInt32(convert(input, CHEAP, S::to_u32)?),
        DType::UInt64 => CpuData::UInt64(convert(input, CHEAP, S::to_u64)?),
        DType::Float16 => CpuData::Float16(convert(input, CHEAP, |x| F16::from_f32(x.to_f32()))?),
        DType::BFloat16 => {
            CpuData::BFloat16(convert(input, CHEAP, |x| Bf16::from_f32(x.to_f32()))?)
        }
        DType::Int64 => CpuData::Int64(convert(input, CHEAP, S::to_i64)?),
        DType::Float32 => CpuData::Float32(convert(input, CHEAP, S::to_f32)?),
        DType::Float64 => CpuData::Float64(convert(input, CHEAP, S::to_f64)?),
        DType::Complex32 => CpuData::Complex32(convert(input, CHEAP, |x| {
            Complex::new(
                F16::from_f32(x.to_f32()),
                F16::from_f32(x.imaginary() as f32),
            )
        })?),
        DType::Complex64 => CpuData::Complex64(convert(input, CHEAP, |x| {
            Complex::new(x.to_f32(), x.imaginary() as f32)
        })?),
        DType::Complex128 => CpuData::Complex128(convert(input, CHEAP, |x| {
            Complex::new(x.to_f64(), x.imaginary())
        })?),
    })
}

fn preview<T>(data: &[T], format: fn(&T) -> String) -> String {
    let shown = if data.len() > 8 { 4 } else { data.len() };
    let items: Vec<String> = data.iter().take(shown).map(format).collect();
    if data.len() > 8 {
        format!("[{}, ... ({} elem)]", items.join(", "), data.len())
    } else {
        format!("[{}]", items.join(", "))
    }
}

impl CpuData {
    fn dtype(&self) -> DType {
        fn dtype_of<T: Element>(_: &[T]) -> DType {
            T::DTYPE
        }
        each!(self, values => dtype_of(values))
    }

    fn zeros(dtype: DType, len: usize) -> Result<Self, TensorError> {
        for_dtype!(dtype, T => Ok(T::wrap(reserve_zeroed(len)?)))
    }
}

#[derive(Clone, Debug)]
pub(super) enum Storage {
    Cpu(CpuData),
}

/// Storage that several tensors can share; cloning shares it.
///
/// Readers take a snapshot and release the lock at once, so no operation ever holds two
/// locks and none can deadlock. A writer changes the data in place, or first copies it if a
/// snapshot is still in use, so a snapshot never changes under its reader.
///
/// The same memory can be read as complex numbers or as their parts. It has the type that was
/// used last, and changing that copies nothing, except if a snapshot is still in use.
#[derive(Clone)]
pub(super) struct SharedStorage {
    data: Arc<RwLock<Arc<Storage>>>,
    // Writes never change these, so reading them needs no lock.
    dtype: DType,
    len: usize,
    /// What a sparse tensor has in the place of elements.
    parts: Option<Arc<Mutex<Parts>>>,
}

impl SharedStorage {
    /// The memory of a sparse tensor, whose own `storage` is empty.
    pub fn sparse(storage: Storage, parts: Mutex<Parts>) -> Self {
        Self {
            parts: Some(Arc::new(parts)),
            ..storage.into()
        }
    }

    pub fn parts(&self) -> Option<&Mutex<Parts>> {
        self.parts.as_deref()
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }

    pub fn len(&self) -> usize {
        self.len
    }

    /// Swap in new data of the same dtype and length, without copying the old data.
    pub fn replace(&self, storage: Storage) {
        debug_assert!(storage.dtype() == self.dtype && storage.len() == self.len);
        *self.data.write().unwrap_or_else(PoisonError::into_inner) = Arc::new(storage);
    }

    /// The same memory as complex numbers, or as their parts. None if it cannot be read like that.
    pub fn read_as(&self, dtype: DType) -> Option<Self> {
        let len = match dtype {
            _ if dtype == self.dtype => self.len,
            _ if dtype == self.dtype.real() => self.len * 2,
            // The last one of an odd count of parts belongs to no complex number.
            _ if dtype.real() == self.dtype => self.len / 2,
            _ => return None,
        };
        Some(Self {
            data: Arc::clone(&self.data),
            dtype,
            len,
            parts: self.parts.clone(),
        })
    }

    /// Whether these are all numbers of the memory, and not only those that it has as this type.
    pub fn is_whole(&self, count: usize) -> bool {
        let parts = |dtype: DType, len: usize| if dtype.is_complex() { 2 * len } else { len };
        let data = self.data.read().unwrap_or_else(PoisonError::into_inner);
        self.parts.is_none()
            && count == self.len
            && parts(self.dtype, count) == parts(data.dtype(), data.len())
    }

    /// Gives the memory the type of this tensor.
    fn retype(&self, data: &mut Arc<Storage>) {
        if data.dtype() != self.dtype {
            let storage = std::mem::replace(data, Arc::new(Storage::Cpu(CpuData::Bool(vec![]))));
            *data = Arc::new(Arc::unwrap_or_clone(storage).retyped());
        }
    }

    /// Whether a write can change the data in place, because no snapshot uses it.
    pub fn is_unshared(&self) -> bool {
        Arc::strong_count(&self.data.read().unwrap_or_else(PoisonError::into_inner)) == 1
    }

    /// Finds this memory again, but does not keep it alive.
    #[cfg(feature = "python")]
    pub fn weak(&self) -> impl Fn() -> Option<Self> + Send + use<> {
        let (data, dtype, len) = (Arc::downgrade(&self.data), self.dtype, self.len);
        move || {
            Some(Self {
                data: data.upgrade()?,
                dtype,
                len,
                parts: None,
            })
        }
    }

    /// How many tensors see writes to this memory: views, and detached tensors.
    pub fn tensors(&self) -> usize {
        Arc::strong_count(&self.data)
    }

    /// Whether writes to one are visible through the other.
    pub fn is_same(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.data, &other.data)
    }

    pub fn read(&self) -> Arc<Storage> {
        // A panicking writer cannot leave the snapshot pointer invalid, so poison is ignored.
        let data = Arc::clone(&self.data.read().unwrap_or_else(PoisonError::into_inner));
        if data.dtype() == self.dtype {
            return data;
        }
        drop(data);
        let mut data = self.data.write().unwrap_or_else(PoisonError::into_inner);
        self.retype(&mut data);
        Arc::clone(&data)
    }

    pub fn write<R>(&self, change: impl FnOnce(&mut Storage) -> R) -> R {
        let mut data = self.data.write().unwrap_or_else(PoisonError::into_inner);
        self.retype(&mut data);
        change(Arc::make_mut(&mut data))
    }
}

impl From<Storage> for SharedStorage {
    fn from(storage: Storage) -> Self {
        Arc::new(storage).into()
    }
}

/// Later writes copy the data first if the snapshot is still in use elsewhere.
impl From<Arc<Storage>> for SharedStorage {
    fn from(storage: Arc<Storage>) -> Self {
        Self {
            dtype: storage.dtype(),
            len: storage.len(),
            data: Arc::new(RwLock::new(storage)),
            parts: None,
        }
    }
}

impl fmt::Debug for SharedStorage {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.read().fmt(formatter)
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub(super) enum BinaryOp {
    Add,
    Sub,
    Mul,
    Div,
    Maximum,
    Minimum,
    BitAnd,
    BitOr,
    BitXor,
    Pow,
    /// Rounded down, like Python's `//`.
    FloorDivide,
    /// With the sign of the divisor, like Python's `%`.
    Remainder,
    /// With the sign of the dividend, like C's `fmod`.
    Fmod,
    /// `clamp` lower bound from a tensor: a NaN bound propagates.
    ClampMin,
    /// `clamp` upper bound from a tensor: a NaN bound propagates.
    ClampMax,
    /// `clamp` lower bound from a number: a NaN bound is ignored.
    ClampMinScalar,
    /// `clamp` upper bound from a number: a NaN bound is ignored.
    ClampMaxScalar,
}

/// True only for NaN: a NaN is unordered even with itself.
fn is_nan<T: PartialOrd>(value: &T) -> bool {
    value.partial_cmp(value).is_none()
}

/// Ties keep `x`, so a -0.0 input survives a +0.0 bound, like PyTorch's scalar loop.
fn at_least<T: Arith>(x: T, bound: T) -> T {
    std::hint::select_unpredictable(x < bound, bound, x)
}

fn at_most<T: Arith>(x: T, bound: T) -> T {
    std::hint::select_unpredictable(x > bound, bound, x)
}

/// For bounds that are tensors: a NaN there is the result.
fn at_least_or_nan<T: Arith>(x: T, bound: T) -> T {
    std::hint::select_unpredictable((x < bound) | is_nan(&bound), bound, x)
}

fn at_most_or_nan<T: Arith>(x: T, bound: T) -> T {
    std::hint::select_unpredictable((x > bound) | is_nan(&bound), bound, x)
}

/// An elementwise comparison producing a bool tensor.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Comparison {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

#[derive(Clone, Copy, Debug)]
pub(super) enum UnaryOp {
    Neg,
    /// Real for complex numbers.
    Abs,
    Square,
    /// Only for complex numbers, like `Sgn`.
    Conj,
    /// The direction of a complex number: with size 1, or 0.
    Sgn,
    BitNot,
    Exp,
    Log,
    Sqrt,
    Relu,
    Sigmoid,
    Tanh,
    Erf,
    Floor,
    Ceil,
    /// To the nearest integer, and halves to the even one.
    Round,
    Sin,
    Cos,
    Tan,
    Atan,
    Log1p,
    Expm1,
    Log2,
    Log10,
}

/// Elementwise arithmetic with PyTorch CPU semantics for one element type.
///
/// `Tensor` rejects bool subtraction, negation and absolute value and bitwise
/// operations on floats, and computes true division in floating point before
/// reaching these kernels, as PyTorch does; those combinations are unreachable here.
pub(super) trait Arith: Element + PartialOrd {
    const ZERO: Self;
    const ONE: Self;
    /// Divide by an element count (the last step of `mean`); floating point only.
    fn div_len(self, len: usize) -> Self;
    fn add(self, other: Self) -> Self;
    fn sub(self, other: Self) -> Self;
    fn mul(self, other: Self) -> Self;
    fn div(self, other: Self) -> Self;
    fn maximum(self, other: Self) -> Self;
    fn minimum(self, other: Self) -> Self;
    /// The number itself, and the same NaN for every NaN.
    fn with_one_nan(self) -> Self {
        self.maximum(self)
    }
    fn neg(self) -> Self;
    fn abs(self) -> Self;
    fn bitand(self, other: Self) -> Self;
    fn bitor(self, other: Self) -> Self;
    fn bitxor(self, other: Self) -> Self;
    fn bitnot(self) -> Self;
    fn pow(self, exponent: Self) -> Self;
    /// An integer divisor is never 0 in these three.
    fn floor_divide(self, other: Self) -> Self;
    fn remainder(self, other: Self) -> Self;
    fn fmod(self, other: Self) -> Self;
    /// A function that is computed in float64 and then rounded.
    fn precisely(self, function: impl Fn(f64) -> f64) -> Self;
    fn exp(self) -> Self;
    fn ln(self) -> Self;
    fn sqrt(self) -> Self;
    fn tanh(self) -> Self;
    fn erf(self) -> Self;
    /// The share of the normal distribution below this number; floats only.
    fn normal(self) -> Self {
        unreachable!("gelu rejects integer and bool input")
    }
    /// `exp` of a number up to 0, with 0 for tiny results; floats only.
    fn exp_below_one(self) -> Self {
        unreachable!("gelu rejects integer and bool input")
    }
    fn floor(self) -> Self;
    fn ceil(self) -> Self;
    fn round(self) -> Self;
    fn sin(self) -> Self;
    fn cos(self) -> Self;
    /// `sin`, or `cos` if `cosine`, of all elements with vector instructions, if there is a way.
    fn vector_sines(_: &[Self], _cosine: bool) -> Option<Result<Vec<Self>, TensorError>> {
        None
    }
    /// The largest or smallest number, with a faster method that only some types and CPUs have.
    fn vector_extremum(_: &[Self], _largest: bool) -> Option<Self> {
        None
    }
    /// The same for each column, joined with `best`. Returns how many columns it has done.
    fn vector_extremes(_best: &mut [Self], _rows: [&[Self]; 4], _largest: bool) -> usize {
        0
    }
    /// Add the product that `multiply` describes to `output`, with Accelerate or `products`.
    /// Returns false if this type or CPU has neither.
    fn library_product(
        _output: &mut [Self],
        _left: &[Self],
        _right: &[Self],
        _sizes: (usize, usize, usize),
        _flipped: [bool; 2],
    ) -> Result<bool, TensorError> {
        Ok(false)
    }
}

/// Bool arithmetic is logical: `+` and maximum are OR, `*` and minimum are AND.
impl Arith for bool {
    const ZERO: Self = false;
    const ONE: Self = true;
    fn div_len(self, _: usize) -> Self {
        unreachable!("mean of bool is rejected by Tensor")
    }
    fn add(self, other: Self) -> Self {
        self | other
    }
    fn sub(self, _: Self) -> Self {
        unreachable!("bool subtraction is rejected by Tensor")
    }
    fn mul(self, other: Self) -> Self {
        self & other
    }
    fn div(self, _: Self) -> Self {
        unreachable!("true division is computed in floating point")
    }
    fn maximum(self, other: Self) -> Self {
        self | other
    }
    fn minimum(self, other: Self) -> Self {
        self & other
    }
    fn neg(self) -> Self {
        unreachable!("bool negation is rejected by Tensor")
    }
    fn abs(self) -> Self {
        unreachable!("bool abs is rejected by Tensor")
    }
    fn bitand(self, other: Self) -> Self {
        self & other
    }
    fn bitor(self, other: Self) -> Self {
        self | other
    }
    fn bitxor(self, other: Self) -> Self {
        self ^ other
    }
    fn bitnot(self) -> Self {
        !self
    }
    fn pow(self, exponent: Self) -> Self {
        self | !exponent
    }
    fn floor_divide(self, _: Self) -> Self {
        unreachable!("bool input is divided in int64")
    }
    fn remainder(self, _: Self) -> Self {
        unreachable!("bool input is divided in int64")
    }
    fn fmod(self, _: Self) -> Self {
        unreachable!("bool input is divided in int64")
    }
    fn precisely(self, _: impl Fn(f64) -> f64) -> Self {
        unreachable!("integer and bool input is converted to float32")
    }
    fn exp(self) -> Self {
        unreachable!("exp converts integer and bool input to float32")
    }
    fn ln(self) -> Self {
        unreachable!("log converts integer and bool input to float32")
    }
    fn sqrt(self) -> Self {
        unreachable!("sqrt converts integer and bool input to float32")
    }
    fn tanh(self) -> Self {
        unreachable!("tanh converts integer and bool input to float32")
    }
    fn erf(self) -> Self {
        unreachable!("erf converts integer and bool input to float32")
    }
    fn floor(self) -> Self {
        self
    }
    fn ceil(self) -> Self {
        self
    }
    fn round(self) -> Self {
        self
    }
    fn sin(self) -> Self {
        unreachable!("sin converts integer and bool input to float32")
    }
    fn cos(self) -> Self {
        unreachable!("cos converts integer and bool input to float32")
    }
}

/// Int64 arithmetic wraps on overflow, like PyTorch's two's-complement kernels.
impl Arith for i64 {
    const ZERO: Self = 0;
    const ONE: Self = 1;
    fn div_len(self, _: usize) -> Self {
        unreachable!("mean of int64 is rejected by Tensor")
    }
    fn add(self, other: Self) -> Self {
        self.wrapping_add(other)
    }
    fn sub(self, other: Self) -> Self {
        self.wrapping_sub(other)
    }
    fn mul(self, other: Self) -> Self {
        self.wrapping_mul(other)
    }
    fn div(self, _: Self) -> Self {
        unreachable!("true division is computed in floating point")
    }
    fn maximum(self, other: Self) -> Self {
        self.max(other)
    }
    fn minimum(self, other: Self) -> Self {
        self.min(other)
    }
    fn neg(self) -> Self {
        self.wrapping_neg()
    }
    fn abs(self) -> Self {
        self.wrapping_abs()
    }
    fn bitand(self, other: Self) -> Self {
        self & other
    }
    fn bitor(self, other: Self) -> Self {
        self | other
    }
    fn bitxor(self, other: Self) -> Self {
        self ^ other
    }
    fn bitnot(self) -> Self {
        !self
    }
    fn pow(self, exponent: Self) -> Self {
        match u32::try_from(exponent) {
            Ok(exponent) => self.wrapping_pow(exponent),
            // Only 1 and -1 have a power that is not rounded to 0 or that repeats.
            Err(_) if self == 1 || (self == -1 && exponent % 2 == 0) => 1,
            Err(_) if self == -1 => -1,
            Err(_) if exponent < 0 || self % 2 == 0 => 0,
            // An odd base repeats after 2^62 steps, a multiple of which can be left out.
            Err(_) => (0..63).rev().fold(1i64, |power, bit| {
                let square = power.wrapping_mul(power);
                if exponent >> bit & 1 == 1 {
                    square.wrapping_mul(self)
                } else {
                    square
                }
            }),
        }
    }
    fn floor_divide(self, other: Self) -> Self {
        let quotient = self.wrapping_div(other);
        let rest = self.wrapping_rem(other);
        quotient - i64::from(rest != 0 && (rest < 0) != (other < 0))
    }
    fn remainder(self, other: Self) -> Self {
        let rest = self.wrapping_rem(other);
        if rest != 0 && (rest < 0) != (other < 0) {
            rest + other
        } else {
            rest
        }
    }
    fn fmod(self, other: Self) -> Self {
        self.wrapping_rem(other)
    }
    fn precisely(self, _: impl Fn(f64) -> f64) -> Self {
        unreachable!("integer and bool input is converted to float32")
    }
    fn exp(self) -> Self {
        unreachable!("exp converts integer and bool input to float32")
    }
    fn ln(self) -> Self {
        unreachable!("log converts integer and bool input to float32")
    }
    fn sqrt(self) -> Self {
        unreachable!("sqrt converts integer and bool input to float32")
    }
    fn tanh(self) -> Self {
        unreachable!("tanh converts integer and bool input to float32")
    }
    fn erf(self) -> Self {
        unreachable!("erf converts integer and bool input to float32")
    }
    fn floor(self) -> Self {
        self
    }
    fn ceil(self) -> Self {
        self
    }
    fn round(self) -> Self {
        self
    }
    fn sin(self) -> Self {
        unreachable!("sin converts integer and bool input to float32")
    }
    fn cos(self) -> Self {
        unreachable!("cos converts integer and bool input to float32")
    }
}

// The C math library, which `std` links too; its own `erf` is not stable yet. shortcut: one
// number at a time; write a vector `erf` for f64 if float64 `gelu` must be fast.
unsafe extern "C" {
    /// Takes and returns plain numbers, so nothing can go wrong.
    pub(super) safe fn erf(x: f64) -> f64;
}

macro_rules! float_arith {
    ($($type:ty, $math:ident, $ln:expr, $sin:expr, $cos:expr, $sines:expr, $erf:expr, $normal:expr, $extremum:expr, $extremes:expr);*) => {$(
        impl Arith for $type {
            const ZERO: Self = 0.0;
            const ONE: Self = 1.0;
            fn library_product(
                output: &mut [Self],
                left: &[Self],
                right: &[Self],
                (m, k, n): (usize, usize, usize),
                flipped: [bool; 2],
            ) -> Result<bool, TensorError> {
                if !reads_flipped(Self::DTYPE, (m, k, n)) {
                    return Ok(false);
                }
                #[cfg(target_os = "macos")]
                accelerate::add_product(output, left, right, (m as _, k as _, n as _), flipped);
                #[cfg(not(target_os = "macos"))]
                products::add_product(output, left, right, (m, k, n), flipped)?;
                Ok(true)
            }
            fn div_len(self, len: usize) -> Self {
                self / len as $type
            }
            fn add(self, other: Self) -> Self {
                self + other
            }
            fn sub(self, other: Self) -> Self {
                self - other
            }
            fn mul(self, other: Self) -> Self {
                self * other
            }
            fn div(self, other: Self) -> Self {
                self / other
            }
            /// IEEE 754-2019 maximum: NaN-propagating and ordering -0.0 below +0.0.
            fn maximum(self, other: Self) -> Self {
                // This compiles to vector instructions. NaN fails comparisons, which chooses `other`.
                let larger = if self > other { self } else { other };
                // Only signed zeros compare equal with different bits.
                let both = <$type>::from_bits(self.to_bits() & other.to_bits());
                let larger = if self == other { both } else { larger };
                if self.is_nan() { <$type>::NAN } else { larger }
            }
            /// IEEE 754-2019 minimum: NaN-propagating and ordering -0.0 below +0.0.
            fn minimum(self, other: Self) -> Self {
                let smaller = if self < other { self } else { other };
                let both = <$type>::from_bits(self.to_bits() | other.to_bits());
                let smaller = if self == other { both } else { smaller };
                if self.is_nan() { <$type>::NAN } else { smaller }
            }
            fn neg(self) -> Self {
                -self
            }
            fn abs(self) -> Self {
                <$type>::abs(self)
            }
            fn bitand(self, _: Self) -> Self {
                unreachable!("bitwise operations on floats are rejected by Tensor")
            }
            fn bitor(self, _: Self) -> Self {
                unreachable!("bitwise operations on floats are rejected by Tensor")
            }
            fn bitxor(self, _: Self) -> Self {
                unreachable!("bitwise operations on floats are rejected by Tensor")
            }
            fn bitnot(self) -> Self {
                unreachable!("bitwise operations on floats are rejected by Tensor")
            }
            fn floor(self) -> Self {
                self.floor()
            }
            fn ceil(self) -> Self {
                self.ceil()
            }
            fn round(self) -> Self {
                self.round_ties_even()
            }
            fn sin(self) -> Self {
                $sin(self)
            }
            fn cos(self) -> Self {
                $cos(self)
            }
            fn pow(self, exponent: Self) -> Self {
                self.powf(exponent)
            }
            fn floor_divide(self, other: Self) -> Self {
                if other == 0.0 {
                    return self / other;
                }
                // As PyTorch and Python do it: exact where `(self / other).floor()` is not.
                let rest = self % other;
                let mut quotient = (self - rest) / other;
                if rest != 0.0 && (rest < 0.0) != (other < 0.0) {
                    quotient -= 1.0;
                }
                if quotient == 0.0 {
                    return (0.0 as $type).copysign(self / other);
                }
                let whole = quotient.floor();
                if quotient - whole > 0.5 { whole + 1.0 } else { whole }
            }
            fn remainder(self, other: Self) -> Self {
                let rest = self % other;
                if rest != 0.0 && (rest < 0.0) != (other < 0.0) {
                    rest + other
                } else {
                    rest
                }
            }
            fn fmod(self, other: Self) -> Self {
                self % other
            }
            fn precisely(self, function: impl Fn(f64) -> f64) -> Self {
                function(self.into()) as $type
            }
            fn exp(self) -> Self {
                vecmath::$math::exp(self)
            }
            fn ln(self) -> Self {
                $ln(self)
            }
            fn sqrt(self) -> Self {
                <$type>::sqrt(self)
            }
            fn tanh(self) -> Self {
                vecmath::$math::tanh(self)
            }
            fn erf(self) -> Self {
                $erf(self)
            }
            fn normal(self) -> Self {
                $normal(self)
            }
            fn exp_below_one(self) -> Self {
                vecmath::$math::exp_below_one(self)
            }
            fn vector_sines(
                input: &[Self],
                cosine: bool,
            ) -> Option<Result<Vec<Self>, TensorError>> {
                $sines(input, cosine)
            }
            fn vector_extremum(values: &[Self], largest: bool) -> Option<Self> {
                $extremum(values, largest)
            }
            fn vector_extremes(best: &mut [Self], rows: [&[Self]; 4], largest: bool) -> usize {
                $extremes(best, rows, largest)
            }
        }
    )*};
}

float_arith!(
    f32, single, vecmath::ln, vecmath::sin, vecmath::cos,
    |x, cosine| Some(vecmath::sines(x, cosine)), vecmath::erf, vecmath::normal, vecmath::extremum,
    vecmath::extremes;
    f64, double, f64::ln, f64::sin, f64::cos, |_, _| None, erf,
    |x| 0.5 * (1.0 + erf(x * std::f64::consts::FRAC_1_SQRT_2)), |_, _| None, |_, _, _| 0
);

/// `Tensor` rejects everything that needs an order, and `Storage::unary` computes the functions
/// of one number.
macro_rules! complex_arith {
    ($($type:ty, $float:ty, $pow:expr);*) => {$(
        impl Arith for $type {
            const ZERO: Self = Complex::new(0.0, 0.0);
            const ONE: Self = Complex::new(1.0, 0.0);
            fn div_len(self, len: usize) -> Self {
                Self::new(self.re / len as $float, self.im / len as $float)
            }
            #[inline(always)]
            fn add(self, other: Self) -> Self {
                self.plus(other)
            }
            #[inline(always)]
            fn sub(self, other: Self) -> Self {
                self.minus(other)
            }
            #[inline(always)]
            fn mul(self, other: Self) -> Self {
                self.times(other)
            }
            fn div(self, other: Self) -> Self {
                self.over(other)
            }
            fn maximum(self, _: Self) -> Self {
                unreachable!("complex numbers have no order")
            }
            fn minimum(self, _: Self) -> Self {
                unreachable!("complex numbers have no order")
            }
            fn with_one_nan(self) -> Self {
                self
            }
            fn neg(self) -> Self {
                Self::new(-self.re, -self.im)
            }
            fn abs(self) -> Self {
                unreachable!("the size of a complex number is real")
            }
            fn bitand(self, _: Self) -> Self {
                unreachable!("complex numbers have no bitwise operations")
            }
            fn bitor(self, _: Self) -> Self {
                unreachable!("complex numbers have no bitwise operations")
            }
            fn bitxor(self, _: Self) -> Self {
                unreachable!("complex numbers have no bitwise operations")
            }
            fn bitnot(self) -> Self {
                unreachable!("complex numbers have no bitwise operations")
            }
            fn pow(self, exponent: Self) -> Self {
                $pow(self, exponent)
            }
            fn floor_divide(self, _: Self) -> Self {
                unreachable!("complex numbers have no order")
            }
            fn remainder(self, _: Self) -> Self {
                unreachable!("complex numbers have no order")
            }
            fn fmod(self, _: Self) -> Self {
                unreachable!("complex numbers have no order")
            }
            /// Only for `rounded`: a number of the kernel in this type.
            fn precisely(self, function: impl Fn(f64) -> f64) -> Self {
                Self::new(function(self.re.into()) as $float, 0.0)
            }
            fn exp(self) -> Self {
                unreachable!("Storage::unary computes this")
            }
            fn ln(self) -> Self {
                unreachable!("Storage::unary computes this")
            }
            fn sqrt(self) -> Self {
                unreachable!("Storage::unary computes this")
            }
            fn tanh(self) -> Self {
                unreachable!("Storage::unary computes this")
            }
            fn erf(self) -> Self {
                unreachable!("erf rejects complex numbers")
            }
            fn floor(self) -> Self {
                unreachable!("complex numbers have no order")
            }
            fn ceil(self) -> Self {
                unreachable!("complex numbers have no order")
            }
            fn round(self) -> Self {
                unreachable!("complex numbers have no order")
            }
            fn sin(self) -> Self {
                unreachable!("Storage::unary computes this")
            }
            fn cos(self) -> Self {
                unreachable!("Storage::unary computes this")
            }
            /// With four products of real matrices, which is much faster than products of
            /// complex numbers, and the same as PyTorch's libraries do.
            fn library_product(
                output: &mut [Self],
                left: &[Self],
                right: &[Self],
                sizes: (usize, usize, usize),
                flipped: [bool; 2],
            ) -> Result<bool, TensorError> {
                if !reads_flipped(Self::DTYPE, sizes) {
                    return Ok(false);
                }
                let parts = |values: &[Self]| -> Result<[Vec<$float>; 2], TensorError> {
                    let (mut re, mut im) = (reserve(values.len())?, reserve(values.len())?);
                    re.extend(values.iter().map(|z| z.re));
                    im.extend(values.iter().map(|z| z.im));
                    Ok([re, im])
                };
                let ([a, b], [c, d]) = (parts(left)?, parts(right)?);
                let mut sum = reserve_zeroed::<$float>(output.len())?;
                let mut multiply = |x: &[$float], y: &[$float], add: fn(&mut Self, $float)| {
                    sum.fill(0.0);
                    <$float>::library_product(&mut sum, x, y, sizes, flipped)?;
                    output.iter_mut().zip(&sum).for_each(|(z, &part)| add(z, part));
                    Ok::<_, TensorError>(())
                };
                multiply(&a, &c, |z, part| z.re += part)?;
                multiply(&b, &d, |z, part| z.re -= part)?;
                multiply(&a, &d, |z, part| z.im += part)?;
                multiply(&b, &c, |z, part| z.im += part)?;
                Ok(true)
            }
        }
    )*};
}

complex_arith!(
    Complex64, f32, |x: Complex64, y: Complex64| {
        complex::pow(x.wide(), y.wide()).narrow()
    };
    Complex128, f64, complex::pow
);

/// Real numbers in pairs as complex ones, in the same memory if its size is even. The last one of
/// an odd count gets a partner that no tensor uses, so that it is not lost.
fn joined<T: Copy>(mut values: Vec<T>) -> Vec<Complex<T>> {
    if !values.capacity().is_multiple_of(2) || !values.len().is_multiple_of(2) {
        let (pairs, last) = values.as_chunks::<2>();
        let pairs = pairs.iter().map(|&[re, im]| Complex::new(re, im));
        return pairs
            .chain(last.iter().map(|&x| Complex::new(x, x)))
            .collect();
    }
    let (pointer, len, capacity) = (values.as_mut_ptr(), values.len(), values.capacity());
    std::mem::forget(values);
    // SAFETY: `Complex<T>` is `repr(C)` with two fields of type T, so it has the alignment of T and
    // twice its size: this describes exactly the same allocation, whose first `len` numbers are
    // initialized. The old vector no longer owns it.
    unsafe { Vec::from_raw_parts(pointer.cast(), len / 2, capacity / 2) }
}

/// The parts of complex numbers one after the other, in the same memory.
fn parted<T: Copy>(mut values: Vec<Complex<T>>) -> Vec<T> {
    let (pointer, len, capacity) = (values.as_mut_ptr(), values.len(), values.capacity());
    std::mem::forget(values);
    // SAFETY: as in `joined`, this describes the same allocation, and every part is initialized.
    // The numbers cannot overflow, because the allocation has fewer than `isize::MAX` bytes.
    unsafe { Vec::from_raw_parts(pointer.cast(), len * 2, capacity * 2) }
}

/// Functions of `Storage::activation`.
#[derive(Clone, Copy, Debug)]
pub(super) enum Activation {
    Gelu {
        approximate: bool,
    },
    /// The slope below 0.
    LeakyRelu(f64),
    HardSwish,
    /// `x * x * x`
    Cube,
}

/// What an optimizer does to each element `x`, given an element of two other storages.
#[derive(Clone, Copy, Debug)]
pub(super) enum Change {
    /// `x + weight * (first - x)`, computed from the nearer end as PyTorch does.
    Towards(f64),
    /// `keep * x + rate * first`
    Scaled { keep: f64, rate: f64 },
    /// `beta * x + (1 - beta) * first * first`
    AverageSquare(f64),
    /// `keep * x - rate * first / (sqrt(second) / correction + eps)`
    AdamStep {
        keep: f64,
        rate: f64,
        correction: f64,
        eps: f64,
    },
}

/// Whole-tensor reductions producing one value of the input dtype.
#[derive(Clone, Copy, Debug)]
pub(super) enum ReduceOp {
    Sum,
    Mean,
    Prod,
    Amax,
    Amin,
}

impl ReduceOp {
    fn apply<T: Arith>(self, values: &[T]) -> Result<T, TensorError> {
        Ok(match self {
            Self::Sum => shared_sum(values),
            // 0 / 0 yields NaN for an empty tensor, as in PyTorch.
            Self::Mean => shared_sum(values).div_len(values.len()),
            Self::Prod => product(values),
            Self::Amax | Self::Amin => {
                let largest = matches!(self, Self::Amax);
                if values.is_empty() {
                    let name = if largest { "amax" } else { "amin" };
                    return Err(TensorError(format!(
                        "{name}(): Expected reduction dim to be specified for input.numel() == 0."
                    )));
                }
                let join = if largest { T::maximum } else { T::minimum };
                let parts = parts_of(values.len(), REDUCED);
                if parts == 1 {
                    return Ok(extremum(values, largest));
                }
                let size = values.len().div_ceil(parts);
                collect(values.len().div_ceil(size), 1, |range| {
                    range.map(|part| {
                        let end = values.len().min((part + 1) * size);
                        extremum(&values[part * size..end], largest)
                    })
                })?
                .into_iter()
                .reduce(join)
                .unwrap_or(values[0])
            }
        })
    }
}

/// How many numbers sums and extrema handle side by side, so that the compiler uses vector
/// instructions. It must be known at compile time; 32 was the fastest for long inputs.
const SIDE_BY_SIDE: usize = 32;

/// The largest or smallest of `values`, which must not be empty.
pub(super) fn extremum<T: Arith>(values: &[T], largest: bool) -> T {
    match T::vector_extremum(values, largest) {
        // The sign of zero and NaN, which has many forms, need the exact method.
        Some(result) if result != T::ZERO && !is_nan(&result) => result,
        _ if largest => best_of(values, |x, best| x > best, T::maximum),
        _ => best_of(values, |x, best| x < best, T::minimum),
    }
}

/// The best of `values`. `exact` also handles NaN and the sign of zero; it is only needed if one
/// of them could be the result.
fn best_of<T: Arith>(values: &[T], better: impl Fn(T, T) -> bool, exact: impl Fn(T, T) -> T) -> T {
    // Fewer than for sums, because most rows are short and the last step joins these.
    const LEN: usize = SIDE_BY_SIDE / 2;
    let exactly = || values[1..].iter().fold(values[0], |a, &b| exact(a, b));
    let (Some(first), Some(last)) = (values.first_chunk::<LEN>(), values.last_chunk::<LEN>())
    else {
        return exactly();
    };
    let (mut best, mut nan) = (*first, [0u32; LEN]);
    // The last chunk may overlap the one before it, which does no harm here.
    for chunk in values.as_chunks::<LEN>().0.iter().chain([last]) {
        for ((best, nan), &x) in best.iter_mut().zip(&mut nan).zip(chunk) {
            *best = if better(x, *best) { x } else { *best };
            *nan |= u32::from(is_nan(&x));
        }
    }
    let result = fold_halves(best, |a, b| if better(b, a) { b } else { a });
    if result == T::ZERO || nan.iter().fold(0, |a, b| a | b) != 0 {
        return exactly();
    }
    result
}

/// Join the results of `LEN` calculations, a power of two: the second half into the first, and again.
#[inline(always)]
fn fold_halves<T: Copy, const LEN: usize>(mut parts: [T; LEN], join: impl Fn(T, T) -> T) -> T {
    let mut half = LEN / 2;
    while half > 0 {
        for index in 0..half {
            parts[index] = join(parts[index], parts[index + half]);
        }
        half /= 2;
    }
    parts[0]
}

/// Pairwise summation: floating-point error grows with log2(n) rather than n.
/// Wrapping int64 addition is associative, so the order does not matter there.
pub(super) fn pairwise_sum<T: Arith>(values: &[T]) -> T {
    pairwise_sum_by(values, values, |x, _| x)
}

/// The product of `values`, multiplied in the same order as in PyTorch on ARM: another order can
/// overflow where PyTorch's does not, and the other way around.
fn product<T: Arith>(values: &[T]) -> T {
    /// Interleaved parts, in four groups that are joined first.
    fn by_parts<T: Arith, const PARTS: usize>(values: &[T]) -> T {
        let (blocks, rest) = values.as_chunks::<PARTS>();
        let mut all = T::ONE;
        if let [first, blocks @ ..] = blocks {
            let mut parts = *first;
            for block in blocks {
                let pairs = parts.iter_mut().zip(block);
                pairs.for_each(|(part, &x)| *part = part.mul(x));
            }
            let group = PARTS / 4;
            for index in 0..group {
                let [a, b, c, d] = [0, 1, 2, 3].map(|part| parts[part * group + index]);
                all = all.mul(a.mul(b).mul(c.mul(d)));
            }
        }
        rest.iter().fold(all, |all, &x| all.mul(x))
    }
    if size_of::<T>() == 4 {
        by_parts::<T, 16>(values)
    } else {
        by_parts::<T, 8>(values)
    }
}

/// How often to split a sum of `len` rows, `elements` in all, for the threads: only as deep as a
/// sum that adds up to `unsplit` rows at once splits all of its branches.
fn levels_of(elements: usize, len: usize, unsplit: usize) -> u32 {
    let mut levels = parts_of(elements, REDUCED).ilog2().min(MOST_LEVELS);
    while levels > 0 && len >> (levels - 1) <= unsplit {
        levels -= 1;
    }
    levels
}

/// The part of `values` that the branch number `index` adds up after splitting `levels` times.
fn branch<T>(mut values: &[T], levels: u32, index: usize) -> &[T] {
    for level in (0..levels).rev() {
        let (first, second) = values.split_at(values.len() / 2);
        values = if index >> level & 1 == 0 {
            first
        } else {
            second
        };
    }
    values
}

fn shared_sum<T: Arith>(values: &[T]) -> T {
    shared_sum_by(values, values, |x, _| x)
}

/// `pairwise_sum_by` by several threads: each adds up some branches of the same tree, so that the
/// result is the same.
fn shared_sum_by<T: Arith>(left: &[T], right: &[T], term: impl Fn(T, T) -> T + Copy + Sync) -> T {
    let levels = levels_of(left.len(), left.len(), LONGEST_SUM);
    let mut sums = [T::ZERO; 1 << MOST_LEVELS];
    let count = 1 << levels;
    for_rows((&mut sums[..count], 1), no_output(), 1, |first, sums, _| {
        (first..).zip(sums).for_each(|(index, sum)| {
            let [left, right] = [left, right].map(|values| branch(values, levels, index));
            *sum = pairwise_sum_by(left, right, term);
        });
    });
    let mut count = count;
    while count > 1 {
        count /= 2;
        for index in 0..count {
            sums[index] = sums[2 * index].add(sums[2 * index + 1]);
        }
    }
    // One form of NaN, see `one_nan`.
    sums[0].with_one_nan()
}

/// The sum of `term(left[i], right[i])` for two slices of one length.
#[inline(always)]
pub(super) fn pairwise_sum_by<T: Arith>(
    left: &[T],
    right: &[T],
    term: impl Fn(T, T) -> T + Copy,
) -> T {
    // Starting from +0.0 makes an all-negative-zero sum +0.0, as in PyTorch.
    let in_order = |left: &[T], right: &[T]| {
        let pairs = left.iter().zip(right);
        pairs.fold(T::ZERO, |sum, (&x, &y)| sum.add(term(x, y)))
    };
    let blocks = |left: &[T], right: &[T]| {
        let mut sums = [T::ZERO; SIDE_BY_SIDE];
        let (left, left_rest) = left.as_chunks::<SIDE_BY_SIDE>();
        let (right, right_rest) = right.as_chunks::<SIDE_BY_SIDE>();
        for (left, right) in left.iter().zip(right) {
            for ((sum, &x), &y) in sums.iter_mut().zip(left).zip(right) {
                *sum = sum.add(term(x, y));
            }
        }
        fold_halves(sums, T::add).add(in_order(left_rest, right_rest))
    };
    sum_in_halves(left, right, &blocks)
}

/// The sums of `x - mean` and of its square, in the order of `pairwise_sum`.
fn moments<T: Arith>(row: &[T], mean: T) -> [T; 2] {
    if row.len() > LONGEST_SUM {
        let (left, right) = row.split_at(row.len() / 2);
        let (left, right) = (moments(left, mean), moments(right, mean));
        return [left[0].add(right[0]), left[1].add(right[1])];
    }
    // Two sums need twice the registers.
    const WIDTH: usize = SIDE_BY_SIDE / 2;
    let (mut sums, mut squares) = ([T::ZERO; WIDTH], [T::ZERO; WIDTH]);
    let (blocks, rest) = row.as_chunks::<WIDTH>();
    // The rest is shorter than a block.
    for block in blocks.iter().map(|block| &block[..]).chain([rest]) {
        for ((sum, square), &x) in sums.iter_mut().zip(&mut squares).zip(block) {
            let moved = x.sub(mean);
            *sum = sum.add(moved);
            *square = square.add(moved.mul(moved));
        }
    }
    [sums, squares].map(|sums| fold_halves(sums, T::add))
}

/// The most elements that are added without splitting them first.
const LONGEST_SUM: usize = 16 * SIDE_BY_SIDE;
/// How often a sum is split for threads.
const MOST_LEVELS: u32 = 6;

/// Split until a part has at most `LONGEST_SUM` elements, and add the sums of the parts.
fn sum_in_halves<T: Arith>(left: &[T], right: &[T], sum: &impl Fn(&[T], &[T]) -> T) -> T {
    if left.len() <= LONGEST_SUM {
        return sum(left, right);
    }
    let middle = left.len() / 2;
    let ((a, b), (c, d)) = (left.split_at(middle), right.split_at(middle));
    sum_in_halves(a, c, sum).add(sum_in_halves(b, d, sum))
}

/// The most rows that `sum_rows` adds without splitting them first.
const MOST_ROWS: usize = 8;
/// The same for rows of fewer than 16 elements with no gaps between them.
const MOST_NARROW_ROWS: usize = 128;

/// Add the rows of `input` that start at `offsets` to `sums`, which must be zeros, in the order
/// of `pairwise_sum`.
fn sum_rows<T: Arith>(input: &[T], offsets: &[usize], sums: &mut [T]) -> Result<(), TensorError> {
    let add = |sums: &mut [T], row: &[T]| {
        for (sum, &value) in sums.iter_mut().zip(row) {
            *sum = sum.add(value);
        }
    };
    /// Add `ROWS` rows at once, which reads and writes `sums` only once.
    fn add_all<T: Arith, const ROWS: usize>(input: &[T], offsets: &[usize], sums: &mut [T]) {
        let len = sums.len();
        let rows: [&[T]; ROWS] = std::array::from_fn(|row| &input[offsets[row]..][..len]);
        for (index, sum) in sums.iter_mut().enumerate() {
            *sum = rows.iter().fold(*sum, |sum, row| sum.add(row[index]));
        }
    }
    let (len, rows) = (sums.len(), offsets.len());
    // The rows do not overlap, so this means that there are no gaps between them.
    let is_table = |offsets: &[usize]| offsets[rows - 1] - offsets[0] == (rows - 1) * len;
    if rows > MOST_ROWS && rows <= MOST_NARROW_ROWS && len < 16 && is_table(offsets) {
        // Eight interleaved parts, because such short rows make no use of vector instructions.
        let mut parts = [T::ZERO; 8 * 16];
        let parts = &mut parts[..8 * len];
        let blocks = input[offsets[0]..][..rows * len].chunks_exact(8 * len);
        let rest = blocks.remainder();
        blocks.for_each(|block| add(parts, block));
        for row in parts.chunks_exact(len).chain(rest.chunks_exact(len)) {
            add(sums, row);
        }
    } else if rows <= MOST_ROWS {
        match offsets.len() {
            8 => add_all::<T, 8>(input, offsets, sums),
            7 => add_all::<T, 7>(input, offsets, sums),
            6 => add_all::<T, 6>(input, offsets, sums),
            5 => add_all::<T, 5>(input, offsets, sums),
            _ => {
                for &offset in offsets {
                    add(sums, &input[offset..offset + sums.len()]);
                }
            }
        }
    } else {
        let (first, second) = offsets.split_at(offsets.len() / 2);
        sum_rows(input, first, sums)?;
        // Short rows need no allocation, which would take longer than adding them.
        let (mut few, mut many);
        few = [T::ZERO; 64];
        let others = match few.get_mut(..sums.len()) {
            Some(few) => few,
            None => {
                many = reserve_zeroed(sums.len())?;
                &mut many[..]
            }
        };
        sum_rows(input, second, others)?;
        add(sums, others);
    }
    Ok(())
}

/// Calculate, for each of the `bases`, the reduction of the elements at `base + offset`.
fn gather_reduce<T: Arith>(
    input: &[T],
    operation: ReduceOp,
    bases: &[usize],
    offsets: &[usize],
) -> Result<Vec<T>, TensorError> {
    if offsets.is_empty() {
        // The result for no elements, or its error.
        return bases.iter().map(|_| operation.apply(&[])).collect();
    }
    let mut output = reserve_zeroed(bases.len())?;
    let failure = Mutex::new(None);
    let keep = |result: Result<(), TensorError>| {
        if let Err(error) = result {
            *failure.lock().unwrap_or_else(PoisonError::into_inner) = Some(error);
        }
    };
    let grain = (REDUCED / offsets.len()).max(1);
    // Outputs that are next to each other have inputs that are too, so read whole rows.
    let width = bases
        .iter()
        .zip(0..)
        .take_while(|&(&base, i)| base == i)
        .count();
    // The offsets increase from 0, so this means that they have no gaps.
    let dense = offsets[offsets.len() - 1] + 1 == offsets.len();
    // Short rows are slower than gathering the elements of each output, except for sums.
    // Products must not be gathered, because that would change their order.
    let sums = !matches!(operation, ReduceOp::Amax | ReduceOp::Amin);
    if (width >= 8 || width > 1 && sums || matches!(operation, ReduceOp::Prod)) && !dense {
        if width == bases.len() {
            reduce_block(input, operation, offsets, &mut output)?;
            one_nan(&mut output);
            return Ok(output);
        }
        let row = width;
        for_rows(
            (&mut output, row),
            no_output(),
            grain,
            |first, output, _| {
                let bases = &bases[first * row..];
                for (output, bases) in output.chunks_mut(width).zip(bases.chunks(width)) {
                    keep(reduce_rows(&input[bases[0]..], operation, offsets, output));
                }
            },
        );
    } else {
        // All runs of elements that are next to each other are as long as the first one.
        let gap = offsets.iter().zip(0..).position(|(&offset, i)| offset != i);
        let run = gap.filter(|&run| {
            run >= SIDE_BY_SIDE && matches!(operation, ReduceOp::Sum | ReduceOp::Mean)
        });
        for_rows((&mut output, 1), no_output(), grain, |first, output, _| {
            if dense && offsets.len() < SIDE_BY_SIDE / 2 {
                return reduce_short(input, operation, &bases[first..], offsets.len(), output);
            }
            let mut slice = Vec::new();
            for (output, &base) in output.iter_mut().zip(&bases[first..]) {
                let result = if dense {
                    operation.apply(&input[base..base + offsets.len()])
                } else if let Some(run) = run {
                    let starts = offsets.iter().step_by(run).map(|&offset| base + offset);
                    slice.clear();
                    slice.extend(starts.map(|start| pairwise_sum(&input[start..start + run])));
                    let sum = pairwise_sum(&slice);
                    Ok(match operation {
                        ReduceOp::Mean => sum.div_len(offsets.len()),
                        _ => sum,
                    })
                } else {
                    slice.clear();
                    slice.extend(offsets.iter().map(|&offset| input[base + offset]));
                    operation.apply(&slice)
                };
                keep(result.map(|result| *output = result));
            }
        });
    }
    one_nan(&mut output);
    match failure.into_inner().unwrap_or_else(PoisonError::into_inner) {
        Some(error) => Err(error),
        None => Ok(output),
    }
}

/// The same results as `ReduceOp::apply` for rows of `len` elements, with little work around them.
fn reduce_short<T: Arith>(
    input: &[T],
    operation: ReduceOp,
    bases: &[usize],
    len: usize,
    output: &mut [T],
) {
    let rows = output.iter_mut().zip(bases);
    let rows = rows.map(|(output, &base)| (output, &input[base..base + len]));
    let sum = |row: &[T]| row.iter().fold(T::ZERO, |sum, &x| sum.add(x));
    match operation {
        ReduceOp::Sum => rows.for_each(|(output, row)| *output = sum(row)),
        ReduceOp::Mean => rows.for_each(|(output, row)| *output = sum(row).div_len(len)),
        ReduceOp::Prod => rows.for_each(|(output, row)| *output = product(row)),
        ReduceOp::Amax if len > 4 => {
            rows.for_each(|(output, row)| *output = extremum(row, true));
        }
        ReduceOp::Amin if len > 4 => {
            rows.for_each(|(output, row)| *output = extremum(row, false));
        }
        ReduceOp::Amax => rows.for_each(|(output, row)| {
            *output = row[1..].iter().fold(row[0], |best, &x| best.maximum(x));
        }),
        ReduceOp::Amin => rows.for_each(|(output, row)| {
            *output = row[1..].iter().fold(row[0], |best, &x| best.minimum(x));
        }),
    }
}

/// Give every NaN the same form. The sign of the sum of two NaNs depends on their order in the
/// compiled code, and so on the number of threads.
fn one_nan<T: Arith>(values: &mut [T]) {
    values.iter_mut().for_each(|x| *x = x.with_one_nan());
}

/// `reduce_rows` by several threads, with the same result.
fn reduce_block<T: Arith>(
    input: &[T],
    operation: ReduceOp,
    offsets: &[usize],
    output: &mut [T],
) -> Result<(), TensorError> {
    let width = output.len();
    let failure = Mutex::new(None);
    let keep = |result: Result<(), TensorError>| {
        if let Err(error) = result {
            *failure.lock().unwrap_or_else(PoisonError::into_inner) = Some(error);
        }
    };
    let product = matches!(operation, ReduceOp::Prod);
    let (elements, rows) = (width.saturating_mul(offsets.len()), offsets.len());
    // The threads share groups of columns, or the rows if that makes use of more threads. The
    // rows of a product must stay in order.
    let by_columns = parts_of(elements, REDUCED).min(width.div_ceil(16));
    let levels = match levels_of(elements, rows, MOST_NARROW_ROWS) {
        levels if product || 1 << levels < by_columns => 0,
        levels => levels,
    };
    if levels == 0 {
        let grain = (REDUCED / rows).max(1);
        for_rows((output, 16), no_output(), grain, |first, output, _| {
            keep(reduce_rows(
                &input[first * 16..],
                operation,
                offsets,
                output,
            ));
        });
    } else {
        let each = match operation {
            ReduceOp::Mean => ReduceOp::Sum,
            _ => operation,
        };
        let mut parts = reserve_zeroed(width << levels)?;
        for_rows((&mut parts, width), no_output(), 1, |first, parts, _| {
            for (index, part) in (first..).zip(parts.chunks_exact_mut(width)) {
                keep(reduce_rows(
                    input,
                    each,
                    branch(offsets, levels, index),
                    part,
                ));
            }
        });
        let mut count = 1 << levels;
        while count > 1 {
            count /= 2;
            for index in 0..count {
                let (before, pair) = parts.split_at_mut(2 * index * width);
                let (first, second) = pair.split_at(width);
                let pairs = first.iter().zip(second);
                let joined = pairs.map(|(&x, &y)| match each {
                    ReduceOp::Amax => x.maximum(y),
                    ReduceOp::Amin => x.minimum(y),
                    _ => x.add(y),
                });
                if index == 0 {
                    let joined: Vec<T> = joined.collect();
                    parts[..width].copy_from_slice(&joined);
                } else {
                    let to = &mut before[index * width..][..width];
                    to.iter_mut().zip(joined).for_each(|(to, x)| *to = x);
                }
            }
        }
        output.copy_from_slice(&parts[..width]);
        if let ReduceOp::Mean = operation {
            let count = offsets.len();
            output.iter_mut().for_each(|sum| *sum = sum.div_len(count));
        }
    }
    match failure.into_inner().unwrap_or_else(PoisonError::into_inner) {
        Some(error) => Err(error),
        None => Ok(()),
    }
}

/// Reduce the rows of `input` that start at `offsets` to one row, `output`, which must be zeros.
fn reduce_rows<T: Arith>(
    input: &[T],
    operation: ReduceOp,
    offsets: &[usize],
    output: &mut [T],
) -> Result<(), TensorError> {
    // Each `join` gets its own loop, which compiles to vector instructions.
    fn fold<T: Arith>(
        input: &[T],
        offsets: &[usize],
        output: &mut [T],
        vector: impl Fn(&mut [T], [&[T]; 4]) -> usize,
        join: impl Fn(T, T) -> T,
    ) -> Result<(), TensorError> {
        let len = output.len();
        output.copy_from_slice(&input[offsets[0]..offsets[0] + len]);
        // Four rows at once, which reads and writes `output` less often.
        let (fours, rest) = offsets[1..].as_chunks::<4>();
        for offsets in fours {
            let rows = offsets.map(|offset| &input[offset..offset + len]);
            let done = vector(output, rows);
            let [a, b, c, d] = rows.map(|row| &row[done..]);
            let rows = a.iter().zip(b).zip(c.iter().zip(d));
            for (best, ((&a, &b), (&c, &d))) in output[done..].iter_mut().zip(rows) {
                *best = join(join(join(join(*best, a), b), c), d);
            }
        }
        for &offset in rest {
            let row = &input[offset..offset + len];
            // The same row four times has the same extremes.
            let done = vector(output, [row; 4]);
            let pairs = output[done..].iter_mut().zip(&row[done..]);
            pairs.for_each(|(best, &x)| *best = join(*best, x));
        }
        Ok(())
    }
    match operation {
        ReduceOp::Sum => sum_rows(input, offsets, output),
        ReduceOp::Mean => {
            sum_rows(input, offsets, output)?;
            let count = offsets.len();
            output.iter_mut().for_each(|sum| *sum = sum.div_len(count));
            Ok(())
        }
        ReduceOp::Prod => fold(input, offsets, output, |_, _| 0, T::mul),
        ReduceOp::Amax => {
            let vector = |best: &mut [T], rows: [&[T]; 4]| T::vector_extremes(best, rows, true);
            fold(input, offsets, output, vector, T::maximum)
        }
        ReduceOp::Amin => {
            let vector = |best: &mut [T], rows: [&[T]; 4]| T::vector_extremes(best, rows, false);
            fold(input, offsets, output, vector, T::minimum)
        }
    }
}

/// A matrix product is computed in tiles of `ROWS` rows and `GROUPS` groups of `LANES` columns,
/// which fit in CPU registers. Compilers only use vector instructions here if the columns are
/// grouped; measure the speed of both float dtypes after any change.
const ROWS: usize = 4;
const GROUPS: usize = 2;
const LANES: usize = 4;
const COLUMNS: usize = GROUPS * LANES;
/// With fewer rows, copying the columns into panels takes longer than it saves.
const ROWS_TO_PACK: usize = 12;
type TileRow<T> = [[T; LANES]; GROUPS];

/// Multiply `R` rows by a panel of columns. Every result adds its products one by one from
/// +0.0, in order, so the size of the tile does not change the rounding.
#[inline(never)]
fn tile<T: Arith, const R: usize>(left: [&[T]; R], panel: &[TileRow<T>]) -> [TileRow<T>; R] {
    let left = left.map(|row| &row[..panel.len()]);
    let mut sums = [[[T::ZERO; LANES]; GROUPS]; R];
    for (index, right) in panel.iter().enumerate() {
        for (sums, row) in sums.iter_mut().zip(left) {
            for (sums, right) in sums.iter_mut().zip(right) {
                *sums = add_scaled(*sums, row[index], right);
            }
        }
    }
    sums
}

#[inline(always)]
fn add_scaled<T: Arith>(mut sums: [T; LANES], scale: T, values: &[T; LANES]) -> [T; LANES] {
    for (sum, &value) in sums.iter_mut().zip(values) {
        *sum = sum.add(scale.mul(value));
    }
    sums
}

/// Some rows of a product whose left matrix has `all_rows`. `matrix` must be zeros.
fn multiply_rows<T: Arith>(
    matrix: &mut [T],
    left: &[T],
    right: &[T],
    (all_rows, k, n): (usize, usize, usize),
) {
    let m = matrix.len() / n;
    let mut panel: Vec<TileRow<T>> = Vec::new();
    // Integer sums may be reordered, so the compiler vectorizes a single column by itself.
    let in_tiles = all_rows >= ROWS_TO_PACK
        && (n > 1 || T::DTYPE != DType::Int64)
        && panel.try_reserve_exact(k).is_ok();
    if !in_tiles {
        // This order reads and writes whole rows.
        for (row, left_row) in matrix.chunks_exact_mut(n).zip(left.chunks_exact(k)) {
            for (&scale, right_row) in left_row.iter().zip(right.chunks_exact(n)) {
                for (out, &value) in row.iter_mut().zip(right_row) {
                    *out = out.add(scale.mul(value));
                }
            }
        }
        return;
    }
    for start in (0..n).step_by(COLUMNS) {
        let width = COLUMNS.min(n - start);
        panel.clear();
        panel.extend(right.chunks_exact(n).map(|row| {
            let mut packed = [[T::ZERO; LANES]; GROUPS];
            packed.as_flattened_mut()[..width].copy_from_slice(&row[start..start + width]);
            packed
        }));
        let mut write = |row: usize, sums: &TileRow<T>| {
            matrix[row * n + start..][..width].copy_from_slice(&sums.as_flattened()[..width]);
        };
        let left_row = |row: usize| &left[row * k..(row + 1) * k];
        let tiled = m - m % ROWS;
        for row in (0..tiled).step_by(ROWS) {
            let sums = tile::<T, ROWS>(std::array::from_fn(|i| left_row(row + i)), &panel);
            (0..ROWS).for_each(|i| write(row + i, &sums[i]));
        }
        for row in tiled..m {
            write(row, &tile([left_row(row)], &panel)[0]);
        }
    }
}

/// A matrix with so many `rows` that is stored column by column, row by row.
fn by_rows<T: Copy>(values: &[T], rows: usize) -> Result<Vec<T>, TensorError> {
    let mut output = reserve(values.len())?;
    for row in 0..rows {
        output.extend(values.iter().skip(row).step_by(rows));
    }
    Ok(output)
}

/// `left @ right` for an `m x k` and a `k x n` matrix; a flipped one is stored column by column.
/// `output` must be zeros. Works on one thread.
pub(super) fn multiply<T: Arith>(
    output: &mut [T],
    left: &[T],
    right: &[T],
    (m, k, n): (usize, usize, usize),
    flipped: [bool; 2],
) -> Result<(), TensorError> {
    if T::library_product(output, left, right, (m, k, n), flipped)? {
        return Ok(());
    }
    let left_rows = flipped[0].then(|| by_rows(left, m)).transpose()?;
    let right_rows = flipped[1].then(|| by_rows(right, k)).transpose()?;
    let left = left_rows.as_deref().unwrap_or(left);
    let right = right_rows.as_deref().unwrap_or(right);
    multiply_rows(output, left, right, (m, k, n));
    Ok(())
}

/// Multiply row-major `m x k` and `k x n` matrices, a pair for each of the `starts` in `left`
/// and `right`, into `m x n` matrices one after the other.
fn matmul_values<T: Arith>(
    left: &[T],
    right: &[T],
    (m, k, n): (usize, usize, usize),
    starts: &[(usize, usize)],
) -> Result<Vec<T>, TensorError> {
    // Accumulating from +0.0 matches PyTorch's sign for zero results.
    let mut output = reserve_zeroed::<T>(starts.len() * m * n)?;
    // The threads share the matrices, or the rows of a single one.
    let rows = if starts.len() > 1 { m } else { ROWS_TO_PACK };
    let grain = (PRODUCTS / k.max(1)).max(1);
    for_rows(
        (&mut output, rows * n),
        no_output(),
        grain,
        |first, output, _| {
            let first_row = first * rows;
            let starts = &starts[first_row / m..];
            for (matrix, &(left_start, right_start)) in output.chunks_mut(m * n).zip(starts) {
                let left = &left[left_start + first_row % m * k..][..matrix.len() / n * k];
                multiply_rows(
                    matrix,
                    left,
                    &right[right_start..right_start + k * n],
                    (m, k, n),
                );
            }
        },
    );
    Ok(output)
}

/// Products of a matrix, stored as `rows` rows of `k` elements, and a vector: one result for each
/// row. `starts` are the places of the matrix and the vector for each product.
fn dots<T: Arith>(
    matrix: &[T],
    vector: &[T],
    (rows, k): (usize, usize),
    starts: impl ExactSizeIterator<Item = (usize, usize)>,
) -> Result<Vec<T>, TensorError> {
    let starts: Vec<_> = starts.collect();
    let product = |x: T, y: T| x.mul(y);
    let results = rows * starts.len();
    if let ([(matrix_start, vector_start)], 1) = (&starts[..], rows) {
        let (row, vector) = (&matrix[*matrix_start..][..k], &vector[*vector_start..][..k]);
        return Ok(vec![shared_sum_by(row, vector, product)]);
    }
    collect(results, (PRODUCTS / k).max(1), |range| {
        range.map(|index| {
            let (matrix_start, vector_start) = starts[index / rows];
            let row = &matrix[matrix_start + index % rows * k..][..k];
            let vector = &vector[vector_start..][..k];
            if k >= 2 * SIDE_BY_SIDE {
                return pairwise_sum_by(row, vector, product);
            }
            let ((row, row_rest), (vector, vector_rest)) =
                (row.as_chunks::<8>(), vector.as_chunks::<8>());
            let mut sums = [T::ZERO; 8];
            for (row, vector) in row.iter().zip(vector) {
                for ((sum, &x), &y) in sums.iter_mut().zip(row).zip(vector) {
                    *sum = sum.add(x.mul(y));
                }
            }
            let rest = row_rest.iter().zip(vector_rest);
            rest.fold(fold_halves(sums, T::add), |sum, (&x, &y)| sum.add(x.mul(y)))
        })
    })
}

/// The grain of `for_matrices` for `count` products that add up `k` numbers for each result: the
/// threads share the matrices, or the rows of each if there are only a few.
fn matrix_grain(count: usize, k: usize) -> usize {
    if count < get_num_threads() {
        usize::MAX
    } else {
        (PRODUCTS / k).max(1)
    }
}

/// Products of `m x 1` and `1 x n` matrices.
fn outer<T: Arith>(
    left: &[T],
    right: &[T],
    (m, n): (usize, usize),
    starts: &[(usize, usize)],
) -> Result<Vec<T>, TensorError> {
    let size = (starts.len() * m * n, n);
    collect_rows(size, no_output(), CHEAP, |first, output, _| {
        for index in first..first + output.len() / n {
            let (left_start, right_start) = starts[index / m];
            let x = left[left_start + index % m];
            // Adding to +0.0 like every other product.
            let row = right[right_start..][..n].iter();
            output.extend(row.map(move |&y| x.mul(y).add(T::ZERO)));
        }
    })
}

/// Whether `column_products` is faster than packing the left matrix for so few columns.
fn few_columns(n: usize, k: usize) -> bool {
    n < 4 && k >= 2 * SIDE_BY_SIDE
}

/// Products of matrices with only a few columns on the right: each element is the sum over a row
/// and a column. `flipped` if the right matrices are stored column by column.
fn column_products<T: Arith>(
    left: &[T],
    right: &[T],
    (m, k, n): (usize, usize, usize),
    starts: &[(usize, usize)],
    flipped: bool,
) -> Result<Vec<T>, TensorError> {
    let columns = |&(_, start): &(usize, usize)| {
        let right = &right[start..start + k * n];
        if flipped {
            Ok(right.to_vec())
        } else {
            by_rows(right, n)
        }
    };
    let columns = starts.iter().map(columns).collect::<Result<Vec<_>, _>>()?;
    let len = starts.len() * m * n;
    collect(len, (PRODUCTS / k).max(1), |range| {
        range.map(|index| {
            let (product, row, column) = (index / (m * n), index / n % m, index % n);
            let row = &left[starts[product].0 + row * k..][..k];
            pairwise_sum_by(row, &columns[product][column * k..][..k], T::mul)
        })
    })
}

/// The same with `library_product`, for sizes that `reads_flipped` accepts.
fn library_products<T: Arith>(
    left: &[T],
    right: &[T],
    (m, k, n): (usize, usize, usize),
    starts: &[(usize, usize)],
    flipped: [bool; 2],
) -> Result<Vec<T>, TensorError> {
    let mut output = reserve_zeroed::<T>(starts.len() * m * n)?;
    for_matrices(
        (&mut output, m * n),
        no_output(),
        matrix_grain(starts.len(), k),
        |index, matrix, _| {
            let (left_start, right_start) = starts[index];
            let left = &left[left_start..left_start + m * k];
            let right = &right[right_start..right_start + k * n];
            T::library_product(matrix, left, right, (m, k, n), flipped).map(drop)
        },
    )?;
    Ok(output)
}

/// Matrix products with Accelerate, the math library that is part of macOS. PyTorch uses it too.
/// It reaches the matrix hardware of Apple's chips, which Rust code cannot use directly.
#[cfg(target_os = "macos")]
mod accelerate {
    use super::{CpuData, Element, Storage, TensorError, reserve, reserve_zeroed};
    use std::ffi::c_int;
    use std::mem::MaybeUninit;

    /// `cblas_sgemm` or `cblas_dgemm`: output = alpha * left @ right + beta * output.
    pub type Gemm<T> = unsafe extern "C" fn(
        order: c_int,
        transpose_left: c_int,
        transpose_right: c_int,
        m: c_int,
        n: c_int,
        k: c_int,
        alpha: T,
        left: *const T,
        left_row: c_int,
        right: *const T,
        right_row: c_int,
        beta: T,
        output: *mut T,
        output_row: c_int,
    );
    const ROW_MAJOR: c_int = 101;
    const NOT_TRANSPOSED: c_int = 111;
    const TRANSPOSED: c_int = 112;

    #[link(name = "Accelerate", kind = "framework")]
    unsafe extern "C" {
        #[rustfmt::skip]
        fn cblas_sgemm(
            order: c_int,
            transpose_left: c_int,
            transpose_right: c_int,
            m: c_int,
            n: c_int,
            k: c_int,
            alpha: f32,
            left: *const f32,
            left_row: c_int,
            right: *const f32,
            right_row: c_int,
            beta: f32,
            output: *mut f32,
            output_row: c_int,
        );
        #[rustfmt::skip]
        fn cblas_dgemm(
            order: c_int,
            transpose_left: c_int,
            transpose_right: c_int,
            m: c_int,
            n: c_int,
            k: c_int,
            alpha: f64,
            left: *const f64,
            left_row: c_int,
            right: *const f64,
            right_row: c_int,
            beta: f64,
            output: *mut f64,
            output_row: c_int,
        );
        fn cblas_sdot(
            len: c_int,
            left: *const f32,
            left_step: c_int,
            right: *const f32,
            right_step: c_int,
        ) -> f32;
        fn cblas_ddot(
            len: c_int,
            left: *const f64,
            left_step: c_int,
            right: *const f64,
            right_step: c_int,
        ) -> f64;
    }

    /// The sum of the products of `len` elements of two float vectors that begin at `starts`; None
    /// for other dtypes and for sizes above Accelerate's limit.
    pub fn dot(
        left: &Storage,
        right: &Storage,
        len: usize,
        starts: (usize, usize),
    ) -> Option<Storage> {
        let size = len.try_into().ok()?;
        Some(Storage::Cpu(match (left, right) {
            (Storage::Cpu(CpuData::Float32(left)), Storage::Cpu(CpuData::Float32(right))) => {
                let (left, right) = (&left[starts.0..][..len], &right[starts.1..][..len]);
                // SAFETY: both slices have `len` elements, and Accelerate reads only those.
                let sum = unsafe { cblas_sdot(size, left.as_ptr(), 1, right.as_ptr(), 1) };
                CpuData::Float32(vec![sum])
            }
            (Storage::Cpu(CpuData::Float64(left)), Storage::Cpu(CpuData::Float64(right))) => {
                let (left, right) = (&left[starts.0..][..len], &right[starts.1..][..len]);
                // SAFETY: as above.
                let sum = unsafe { cblas_ddot(size, left.as_ptr(), 1, right.as_ptr(), 1) };
                CpuData::Float64(vec![sum])
            }
            _ => return None,
        }))
    }

    /// `Storage::matmul` for floats; None for other dtypes and for sizes above Accelerate's limit.
    pub fn matmul(
        left: &Storage,
        right: &Storage,
        (m, k, n): (usize, usize, usize),
        starts: &[(usize, usize)],
        flipped: [bool; 2],
    ) -> Result<Option<Storage>, TensorError> {
        let (Ok(rows), Ok(inner), Ok(columns)) = (m.try_into(), k.try_into(), n.try_into()) else {
            return Ok(None);
        };
        let sizes = (rows, inner, columns);
        let data = match (left, right) {
            (Storage::Cpu(CpuData::Float32(left)), Storage::Cpu(CpuData::Float32(right))) => {
                CpuData::Float32(products(left, right, sizes, starts, flipped)?)
            }
            (Storage::Cpu(CpuData::Float64(left)), Storage::Cpu(CpuData::Float64(right))) => {
                CpuData::Float64(products(left, right, sizes, starts, flipped)?)
            }
            _ => return Ok(None),
        };
        Ok(Some(Storage::Cpu(data)))
    }

    pub trait Library: Element {
        const ZERO: Self;
        const ONE: Self;
        const GEMM: Gemm<Self>;
    }
    impl Library for f32 {
        const ZERO: Self = 0.0;
        const ONE: Self = 1.0;
        const GEMM: Gemm<Self> = cblas_sgemm;
    }
    impl Library for f64 {
        const ZERO: Self = 0.0;
        const ONE: Self = 1.0;
        const GEMM: Gemm<Self> = cblas_dgemm;
    }

    fn products<T: Library>(
        left: &[T],
        right: &[T],
        (m, k, n): (c_int, c_int, c_int),
        starts: &[(usize, usize)],
        flipped: [bool; 2],
    ) -> Result<Vec<T>, TensorError> {
        let [left_len, right_len, len] =
            [(m, k), (k, n), (m, n)].map(|(a, b)| a as usize * b as usize);
        let total = starts.len() * len;
        // Adding to +0.0 keeps sums from becoming -0.0, which happens for small k. For large
        // results, writing the zeros first takes longer than it is worth.
        let large = total >= 4096 && k >= 32;
        let (mut output, keep) = if large {
            (reserve::<T>(total)?, T::ZERO)
        } else {
            let mut zeros = reserve_zeroed::<T>(total)?;
            zeros.clear();
            (zeros, T::ONE)
        };
        let slots = output.spare_capacity_mut()[..total].chunks_exact_mut(len);
        for (matrix, &(left_start, right_start)) in slots.zip(starts) {
            let left = &left[left_start..left_start + left_len];
            let right = &right[right_start..right_start + right_len];
            product(matrix, left, right, (m, k, n), flipped, keep);
        }
        // SAFETY: there is room for `total` elements, and there is a start for each matrix, so
        // that `product` has written all of them.
        unsafe { output.set_len(total) };
        Ok(output)
    }

    /// Add `left @ right` to `output`. No size may be 0.
    pub fn add_product<T: Library>(
        output: &mut [T],
        left: &[T],
        right: &[T],
        sizes: (c_int, c_int, c_int),
        flipped: [bool; 2],
    ) {
        // SAFETY: `MaybeUninit<T>` has the layout of `T`, and `product` only writes elements.
        let output = unsafe { &mut *(std::ptr::from_mut(output) as *mut [MaybeUninit<T>]) };
        product(output, left, right, sizes, flipped, T::ONE);
    }

    /// `output = left @ right + keep * output`. With 0 for `keep`, the output is not read.
    fn product<T: Library>(
        output: &mut [MaybeUninit<T>],
        left: &[T],
        right: &[T],
        (m, k, n): (c_int, c_int, c_int),
        flipped: [bool; 2],
        keep: T,
    ) {
        assert!(m > 0 && k > 0 && n > 0);
        let len = |a: c_int, b: c_int| a as usize * b as usize;
        assert_eq!(
            [left.len(), right.len(), output.len()],
            [len(m, k), len(k, n), len(m, n)]
        );
        let order = flipped.map(|flipped| if flipped { TRANSPOSED } else { NOT_TRANSPOSED });
        // How far apart the stored rows are: a flipped matrix is stored as k x m or n x k.
        let left_row = if flipped[0] { m } else { k };
        let right_row = if flipped[1] { k } else { n };
        // SAFETY: `GEMM` has the C signature of CBLAS. The slices hold exactly the m x k,
        // k x n and m x n elements that it reads or writes, in either order, as checked above,
        // and the output is borrowed mutably, so it does not overlap the inputs. No size is 0.
        // CBLAS does not read the output if beta is 0, so that it may be uninitialized.
        unsafe {
            T::GEMM(
                ROW_MAJOR,
                order[0],
                order[1],
                m,
                n,
                k,
                T::ONE,
                left.as_ptr(),
                left_row,
                right.as_ptr(),
                right_row,
                keep,
                output.as_mut_ptr().cast(),
                n,
            );
        }
    }
}

/// Whether `library_product` works for matrices of these sizes, so that `Storage::matmul` can read
/// those that are stored column by column.
pub(crate) fn reads_flipped(dtype: DType, (m, k, n): (usize, usize, usize)) -> bool {
    use DType::*;
    matches!(dtype, Float32 | Float64 | Complex64 | Complex128)
        && if cfg!(target_os = "macos") {
            // The limit of Accelerate.
            [m, k, n].iter().all(|&size| size <= i32::MAX as usize)
        } else {
            products::available()
        }
}

/// The positions of a filter that slides over images of the shape (channels, height, width).
/// The other pairs are for the height and the width.
#[derive(Clone, Copy)]
pub(crate) struct Windows {
    pub batch: usize,
    pub image: [usize; 3],
    pub kernel: [usize; 2],
    pub stride: [usize; 2],
    /// How far apart the elements of the filter are.
    pub dilation: [usize; 2],
    /// Zeros above and to the left of the image. `output` says how many are on the other sides.
    pub padding: [usize; 2],
    /// The number of positions.
    pub output: [usize; 2],
}

/// One row or column of the result of an average pooling: it averages the rows or columns
/// `from..to` of the image and divides by `size`.
pub(crate) struct Region {
    pub from: usize,
    pub to: usize,
    pub size: usize,
}

/// The regions of an average pooling of images of the size `image`.
pub(crate) struct Regions {
    pub image: [usize; 2],
    pub rows: Vec<Region>,
    pub columns: Vec<Region>,
}

/// One row or column of a resized image: `1 - share` of the row or column `low` of the image, and
/// `share` of `high`.
pub(crate) struct Mix {
    pub low: usize,
    pub high: usize,
    pub share: f64,
}

/// How the pixels of a resized image come from an image of the size `image`.
pub(crate) struct Resizing {
    pub image: [usize; 2],
    pub rows: Vec<Mix>,
    pub columns: Vec<Mix>,
    /// Whether rows and columns are mixed; otherwise only `low` counts.
    pub mixed: [bool; 2],
}

impl Windows {
    /// The same positions on `batch` images.
    fn images(&self, batch: usize) -> Self {
        Self { batch, ..*self }
    }

    /// Call `visit(pixel, patch offset, len, step)` for each row of positions at which one
    /// element of the filter lies on the image: it sees `len` pixels that are `step` apart.
    /// Patches are stored as a matrix for each image, with a row for each element of the filter
    /// (channels, height, width) and a column for each position.
    fn for_each_row(&self, mut visit: impl FnMut(usize, usize, usize, usize)) {
        let ([channels, height, width], step) = (self.image, self.stride[1]);
        // The elements of the filter that lie on the image at any position, for each direction.
        let on_image = |axis: usize, size: usize| {
            let farthest = (self.output[axis] - 1) * self.stride[axis];
            let (padding, dilation) = (self.padding[axis], self.dilation[axis]);
            let end = (padding + size).div_ceil(dilation).min(self.kernel[axis]);
            padding.saturating_sub(farthest).div_ceil(dilation)..end
        };
        if self.output.contains(&0) {
            return;
        }
        let (kernel_rows, kernel_columns) = (on_image(0, height), on_image(1, width));
        for channel in 0..self.batch * channels {
            let (first_element, channel) = (
                channel * self.kernel[0] * self.kernel[1],
                channel * height * width,
            );
            for kernel_row in kernel_rows.clone() {
                for kernel_column in kernel_columns.clone() {
                    let element = first_element + kernel_row * self.kernel[1] + kernel_column;
                    let mut patch = element * self.output[0] * self.output[1];
                    let kernel_row = kernel_row * self.dilation[0];
                    let kernel_column = kernel_column * self.dilation[1];
                    // The positions at which this element is right of the left padding, and left
                    // of the right padding.
                    let first = self.padding[1].saturating_sub(kernel_column).div_ceil(step);
                    let end = (self.padding[1] + width).saturating_sub(kernel_column);
                    let end = end.div_ceil(step).min(self.output[1]);
                    for top in 0..self.output[0] {
                        // Counted from the edge of the padding.
                        let row = top * self.stride[0] + kernel_row;
                        let on_image = (self.padding[0]..self.padding[0] + height).contains(&row);
                        if on_image && first < end {
                            let row = channel + (row - self.padding[0]) * width;
                            let column = first * step + kernel_column - self.padding[1];
                            visit(row + column, patch + first, end - first, step);
                        }
                        patch += self.output[1];
                    }
                }
            }
        }
    }

    /// The rows and columns from the first to the last pixel under the filter at any position.
    fn span(&self) -> [usize; 2] {
        [0, 1].map(|axis| {
            let positions = (self.output[axis] - 1).saturating_mul(self.stride[axis]);
            let kernel = (self.kernel[axis] - 1).saturating_mul(self.dilation[axis]);
            positions.saturating_add(kernel).saturating_add(1)
        })
    }

    /// The place of a pixel in a row of a `padded` image.
    fn place(&self, column: usize) -> usize {
        let step = self.stride[1];
        column / step + column % step * self.span()[1].div_ceil(step)
    }

    /// The length of a row of a `padded` image.
    fn row(&self) -> usize {
        let (step, columns) = (self.stride[1], self.span()[1]);
        columns.div_ceil(step) * step.min(columns)
    }

    /// Where the pixel under each element of a filter is in a `padded` image, for the first position.
    fn offsets(&self) -> Result<Vec<usize>, TensorError> {
        let ([channels, ..], [rows, _]) = (self.image, self.span());
        let mut offsets = reserve(channels * self.kernel[0] * self.kernel[1])?;
        for channel in 0..channels {
            for row in 0..self.kernel[0] {
                let start = (channel * rows + row * self.dilation[0]) * self.row();
                let columns = 0..self.kernel[1];
                offsets.extend(columns.map(|column| start + self.place(column * self.dilation[1])));
            }
        }
        Ok(offsets)
    }

    /// One image with the zeros of the padding around it. If the filters move by more than one
    /// column, the pixels of a row are in the order in which the positions need them: first those
    /// that are whole steps from the first pixel, then those from the second one, and so on.
    /// `more` zeros follow at the end.
    fn padded<T: Arith>(&self, image: &[T], more: usize) -> Result<Vec<T>, TensorError> {
        let ([channels, height, width], [rows, columns]) = (self.image, self.span());
        let ([above, before], step, row_len) = (self.padding, self.stride[1], self.row());
        let mut padded = reserve_zeroed(channels * rows * row_len + more)?;
        let len = width.min(columns.saturating_sub(before));
        if len > 0 {
            for channel in 0..channels {
                for row in 0..height.min(rows.saturating_sub(above)) {
                    let to = (channel * rows + above + row) * row_len;
                    let from = (channel * height + row) * width;
                    let pixels = &image[from..from + len];
                    for first in 0..step.min(len) {
                        let to = to + self.place(before + first);
                        if step == 1 {
                            padded[to..to + len].copy_from_slice(pixels);
                        } else {
                            let pixels = pixels[first..].iter().step_by(step);
                            let targets = padded[to..].iter_mut().zip(pixels);
                            targets.for_each(|(to, &pixel)| *to = pixel);
                        }
                    }
                }
            }
        }
        Ok(padded)
    }

    /// Pack the given elements of the filter (rows) and positions (columns) of the patches of one
    /// `padded` image for `products`, without writing the patches first.
    fn pack<T: products::Float>(
        &self,
        tiles: &mut [T],
        padded: &[T],
        offsets: &[usize],
        positions: Range<usize>,
    ) {
        let width = T::COLUMNS;
        let firsts = positions.clone().step_by(width);
        for (tile, first) in tiles.chunks_exact_mut(offsets.len() * width).zip(firsts) {
            let end = positions.end.min(first + width);
            let mut place = first;
            // The positions of a tile can lie in several rows of the image.
            while place < end {
                let (row, column) = (place / self.output[1], place % self.output[1]);
                let len = (self.output[1] - column).min(end - place);
                let start = row * self.stride[0] * self.row() + column;
                let to = place - first;
                for (tile, &offset) in tile.chunks_exact_mut(width).zip(offsets) {
                    let pixels = &padded[start + offset..][..len];
                    if len == width {
                        // A copy of a fixed size is only a few instructions.
                        tile[..T::COLUMNS].copy_from_slice(&pixels[..T::COLUMNS]);
                    } else {
                        tile[to..to + len].copy_from_slice(pixels);
                    }
                }
                place += len;
            }
        }
    }

    /// The convolution of images with only a few filters for each group of channels: every row of
    /// the result is a sum of rows of the image. The filters move by one column at a time.
    fn convolve_few<T: products::Float>(
        &self,
        input: &[T],
        filters: &[T],
        groups: usize,
    ) -> Result<Vec<T>, TensorError> {
        let [channels, height, width] = self.image;
        let group = Self {
            batch: 1,
            image: [channels / groups, height, width],
            ..*self
        };
        let pixels = group.image.iter().product::<usize>();
        let k = group.image[0] * self.kernel[0] * self.kernel[1];
        let (m, n) = (filters.len() / groups / k, self.output[0] * self.output[1]);
        let offsets = group.offsets()?;
        let mut output = reserve_zeroed::<T>(self.batch * groups * m * n)?;
        for_matrices(
            (&mut output, m * n),
            no_output(),
            (PRODUCTS / k).max(1),
            |index, output, _| {
                let image = group.padded(&input[index * pixels..(index + 1) * pixels], 0)?;
                let filters = filters[index % groups * m * k..].chunks_exact(k);
                for (output, filter) in output.chunks_exact_mut(n).zip(filters) {
                    for (top, sums) in output.chunks_exact_mut(self.output[1]).enumerate() {
                        let image = &image[top * self.stride[0] * self.row()..];
                        products::add_parts(sums, filter, image, &offsets);
                    }
                }
                Ok(())
            },
        )?;
        Ok(output)
    }

    /// The convolution of images with filters that see all channels: for each image, the matrix
    /// product of the filters and the patches.
    fn convolve<T: products::Float>(
        &self,
        input: &[T],
        filters: &[T],
        groups: usize,
        few: bool,
    ) -> Result<Vec<T>, TensorError> {
        if few {
            return self.convolve_few(input, filters, groups);
        }
        let k = self.image[0] * self.kernel[0] * self.kernel[1];
        let (m, n) = (filters.len() / k, self.output[0] * self.output[1]);
        // The end of a short row would waste most of a tile.
        let width = self.output[1];
        let direct = width.next_multiple_of(T::COLUMNS) * 4 <= width * 5;
        let offsets = self.offsets()?;
        let pixels = self.image.iter().product::<usize>();
        let filters = products::pack_left(filters, (m, k))?;
        let mut output = reserve_zeroed::<T>(self.batch * m * n)?;
        for_matrices(
            (&mut output, m * n),
            no_output(),
            matrix_grain(self.batch, k),
            |index, output, _| {
                let image = &input[index * pixels..(index + 1) * pixels];
                let image = self.padded(image, T::COLUMNS)?;
                if direct {
                    let positions = products::Positions {
                        image: &image,
                        offsets: &offsets,
                        // With a single row, the step can be huge, but it is not used.
                        step: self.stride[0].saturating_mul(self.row()),
                        size: self.output,
                    };
                    products::add_from_image(output, &filters, m, &positions);
                    return Ok(());
                }
                T::add_packed(
                    output,
                    products::Left::Packed(&filters),
                    (m, k, n),
                    |tiles, elements, positions| {
                        self.pack(tiles, &image, &offsets[elements], positions);
                    },
                )
            },
        )?;
        Ok(output)
    }
}

/// `value` in the dtype of a tensor.
pub(super) fn rounded<T: Arith>(value: f64) -> T {
    T::ZERO.precisely(|_| value)
}

/// `low`, `high` and their shares, in the dtype of the images.
fn shares<T: Arith>(mixes: &[Mix]) -> Result<Vec<(usize, usize, T, T)>, TensorError> {
    let convert = |mix: &Mix| {
        (
            mix.low,
            mix.high,
            rounded(1.0 - mix.share),
            rounded(mix.share),
        )
    };
    let mut shares = reserve(mixes.len())?;
    shares.extend(mixes.iter().map(convert));
    Ok(shares)
}

/// Map a storage to a new storage of the same dtype with a generic kernel that only moves values.
macro_rules! keep_dtype {
    (@ $storage:expr, $values:ident => $body:expr; $($dtype:ident)*) => {
        match $storage {
            $(Storage::Cpu(CpuData::$dtype($values)) => Storage::Cpu(CpuData::$dtype($body)),)*
        }
    };
    ($storage:expr, $values:ident => $body:expr) => {
        with_dtypes!(keep_dtype!($storage, $values => $body))
    };
}

/// Adds each row of `values` to the row of `output` that `rows` names.
fn add_each_row<T: Arith>(output: &mut [T], values: &[T], rows: &[usize], width: usize) {
    for (index, &row) in rows.iter().enumerate() {
        let sums = output[row * width..(row + 1) * width].iter_mut();
        for (sum, &value) in sums.zip(&values[index * width..(index + 1) * width]) {
            *sum = Arith::add(*sum, value);
        }
    }
}

#[cfg(feature = "python")]
/// A sparse matrix by rows: the values of row `i` are at `starts[i]..starts[i + 1]`.
pub(super) struct SparseRows {
    pub starts: Vec<usize>,
    /// The column of each value, and where it is in memory.
    pub places: Vec<(usize, usize)>,
}

/// The product of a sparse matrix and a dense one with `width` columns.
#[cfg(feature = "python")]
fn sparse_products<T: Arith>(
    rows: &SparseRows,
    values: &[T],
    dense: &[T],
    width: usize,
) -> Result<Vec<T>, TensorError> {
    let height = rows.starts.len() - 1;
    let mut output = reserve_zeroed::<T>(height * width)?;
    let grain = PRODUCTS.saturating_mul(height) / rows.places.len().max(1);
    for_rows(
        (&mut output, width),
        no_output(),
        grain.max(1),
        |first, output, _| {
            for (row, output) in output.chunks_mut(width).enumerate() {
                let places = rows.starts[first + row]..rows.starts[first + row + 1];
                for &(column, place) in &rows.places[places] {
                    let (value, line) = (values[place], &dense[column * width..][..width]);
                    for (sum, &other) in output.iter_mut().zip(line) {
                        *sum = Arith::add(*sum, Arith::mul(value, other));
                    }
                }
            }
        },
    );
    Ok(output)
}

/// Two sparse matrices by rows, for their product.
#[cfg(feature = "python")]
pub(super) struct Factors<'a> {
    /// Where the values of each row that is not empty begin on the left.
    pub rows: &'a [usize],
    /// The column of each value on the left.
    pub columns: &'a [i64],
    /// Where the values of each row begin on the right, and the end of the last one.
    pub starts: &'a [i64],
    /// The column of each value on the right.
    pub targets: &'a [i64],
}

/// The columns and the values of some rows of a product, and how many each row has.
#[cfg(feature = "python")]
type Rows<T> = (Vec<T>, Vec<usize>, Vec<i64>);

#[cfg(feature = "python")]
fn sparse_product<T: Arith>(
    left: &[T],
    right: &[T],
    factors: &Factors<'_>,
) -> Result<Rows<T>, TensorError> {
    let places = |column: i64| {
        let column = column as usize;
        factors.starts[column] as usize..factors.starts[column + 1] as usize
    };
    let work: usize = factors.columns.iter().map(|&x| places(x).len()).sum();
    let count = factors.rows.len();
    let blocks = parts_of(work, COSTLY).min(count).max(1) * 4;
    let mut parts: Vec<Rows<T>> = Vec::new();
    parts.resize_with(blocks, Default::default);
    for_matrices((&mut parts, 1), no_output(), 1, |block, part, _| {
        let (values, counts, columns) = &mut part[0];
        let mut row: Vec<(i64, T)> = Vec::new();
        for index in block * count / blocks..(block + 1) * count / blocks {
            let end = factors.rows.get(index + 1).copied();
            let line = factors.rows[index]..end.unwrap_or(left.len());
            row.clear();
            for (&column, &value) in factors.columns[line.clone()].iter().zip(&left[line]) {
                let places = places(column);
                let pairs = factors.targets[places.clone()].iter().zip(&right[places]);
                row.extend(pairs.map(|(&target, &other)| (target, value.mul(other))));
            }
            // Products for the same place keep their order, so the sum is always the same.
            row.sort_by_key(|&(target, _)| target);
            let before = columns.len();
            for same in row.chunk_by(|a, b| a.0 == b.0) {
                let sum = same[1..].iter().fold(same[0].1, |sum, x| sum.add(x.1));
                columns.push(same[0].0);
                values.push(sum);
            }
            counts.push(columns.len() - before);
        }
        Ok(())
    })?;
    let total = parts.iter().map(|part| part.0.len()).sum();
    let mut all = (reserve(total)?, reserve(count)?, reserve(total)?);
    for (values, counts, columns) in &parts {
        all.0.extend_from_slice(values);
        all.1.extend_from_slice(counts);
        all.2.extend_from_slice(columns);
    }
    Ok(all)
}

/// `keep_dtype` for kernels that calculate, in `DType::wide`.
macro_rules! calculate {
    ($storage:expr, $values:ident => $body:expr) => {{
        let (storage, wide) = ($storage, $storage.widened()?);
        let result = match wide.as_ref().unwrap_or(storage) {
            Storage::Cpu(CpuData::Bool($values)) => Storage::Cpu(CpuData::Bool($body)),
            Storage::Cpu(CpuData::Int64($values)) => Storage::Cpu(CpuData::Int64($body)),
            Storage::Cpu(CpuData::Float32($values)) => Storage::Cpu(CpuData::Float32($body)),
            Storage::Cpu(CpuData::Float64($values)) => Storage::Cpu(CpuData::Float64($body)),
            Storage::Cpu(CpuData::Complex64($values)) => Storage::Cpu(CpuData::Complex64($body)),
            Storage::Cpu(CpuData::Complex128($values)) => Storage::Cpu(CpuData::Complex128($body)),
            _ => return Err(not_wide()),
        };
        match wide {
            Some(_) => result.cast(storage.dtype())?,
            None => result,
        }
    }};
}

fn not_wide() -> TensorError {
    TensorError("internal error: this kernel needs a wide dtype".into())
}

pub(super) struct BroadcastLayout<'a> {
    pub shape: &'a [usize],
    pub left_strides: &'a [usize],
    pub right_strides: &'a [usize],
}

/// An empty vector with room for `len` elements, or an error instead of an abort.
pub(super) fn reserve<T>(len: usize) -> Result<Vec<T>, TensorError> {
    let mut data = Vec::new();
    data.try_reserve_exact(len)
        .map_err(|error| TensorError(format!("Cannot allocate tensor storage: {error}")))?;
    Ok(data)
}

/// Allocate initialized positive-zero storage while preserving fallible allocation.
pub(super) fn reserve_zeroed<T: Element>(len: usize) -> Result<Vec<T>, TensorError> {
    if len == 0 {
        return Ok(Vec::new());
    }
    let layout =
        Layout::array::<T>(len).map_err(|_| TensorError("Tensor storage size overflows".into()))?;
    // SAFETY: Layout::array checks size and alignment, and len is nonzero
    // (every Element type has nonzero size). The global allocator returns
    // zero-initialized memory or null.
    let pointer = unsafe { alloc_zeroed(layout) }.cast::<T>();
    if pointer.is_null() {
        return Err(TensorError("Cannot allocate zeroed tensor storage".into()));
    }
    // SAFETY: the exact allocation layout matches len T elements. Element is
    // implemented only for bool, integers, floats and pairs of floats, whose all-zero bits
    // are the valid values false, 0 and +0.0. Vec takes exclusive ownership using the
    // global allocator. No uninitialized element is exposed and no pointer is reused.
    Ok(unsafe { Vec::from_raw_parts(pointer, len, len) })
}

pub(super) fn ew_add<T: Arith>(a: &[T], b: &[T]) -> Result<Vec<T>, TensorError> {
    zip_map(a, b, CHEAP, T::add)
}

pub(super) fn ew_sub<T: Arith>(a: &[T], b: &[T]) -> Result<Vec<T>, TensorError> {
    zip_map(a, b, CHEAP, T::sub)
}

pub(super) fn ew_mul<T: Arith>(a: &[T], b: &[T]) -> Result<Vec<T>, TensorError> {
    zip_map(a, b, CHEAP, T::mul)
}

pub(super) fn ew_div<T: Arith>(a: &[T], b: &[T]) -> Result<Vec<T>, TensorError> {
    zip_map(a, b, CHEAP, T::div)
}

fn unary_values<T: Arith>(input: &[T], operation: UnaryOp) -> Result<Vec<T>, TensorError> {
    match operation {
        UnaryOp::Neg => convert(input, CHEAP, T::neg),
        UnaryOp::Abs => convert(input, CHEAP, T::abs),
        UnaryOp::Square => convert(input, CHEAP, |value| value.mul(value)),
        UnaryOp::Conj | UnaryOp::Sgn => Err(TensorError(
            "internal error: only for complex numbers".into(),
        )),
        UnaryOp::BitNot => convert(input, CHEAP, T::bitnot),
        UnaryOp::Exp => convert(input, COSTLY, T::exp),
        UnaryOp::Log => convert(input, COSTLY, T::ln),
        UnaryOp::Sqrt => convert(input, CHEAP, T::sqrt),
        // Written so that NaN and -0.0 stay, as in PyTorch's scalar path.
        UnaryOp::Relu => convert(input, CHEAP, |x| if x < T::ZERO { T::ZERO } else { x }),
        UnaryOp::Sigmoid => convert(input, COSTLY, |x| T::ONE.div(T::ONE.add(x.neg().exp()))),
        UnaryOp::Tanh => convert(input, COSTLY, T::tanh),
        UnaryOp::Erf => convert(input, COSTLY, T::erf),
        UnaryOp::Floor => convert(input, CHEAP, T::floor),
        UnaryOp::Ceil => convert(input, CHEAP, T::ceil),
        UnaryOp::Round => convert(input, CHEAP, T::round),
        UnaryOp::Sin => {
            T::vector_sines(input, false).unwrap_or_else(|| convert(input, COSTLY, T::sin))
        }
        UnaryOp::Cos => {
            T::vector_sines(input, true).unwrap_or_else(|| convert(input, COSTLY, T::cos))
        }
        UnaryOp::Tan => convert(input, COSTLY, |x| x.precisely(f64::tan)),
        UnaryOp::Atan => convert(input, COSTLY, |x| x.precisely(f64::atan)),
        UnaryOp::Log1p => convert(input, COSTLY, |x| x.precisely(f64::ln_1p)),
        UnaryOp::Expm1 => convert(input, COSTLY, |x| x.precisely(f64::exp_m1)),
        UnaryOp::Log2 => convert(input, COSTLY, |x| x.precisely(f64::log2)),
        UnaryOp::Log10 => convert(input, COSTLY, |x| x.precisely(f64::log10)),
    }
}

// Matching the operation outside the loop keeps each kernel monomorphic and vectorizable.
fn contiguous_values<T: Arith>(
    left: &[T],
    right: &[T],
    operation: BinaryOp,
) -> Result<Vec<T>, TensorError> {
    match operation {
        BinaryOp::Add => ew_add(left, right),
        BinaryOp::Sub => ew_sub(left, right),
        BinaryOp::Mul => ew_mul(left, right),
        BinaryOp::Div => ew_div(left, right),
        BinaryOp::Maximum => zip_map(left, right, CHEAP, T::maximum),
        BinaryOp::Minimum => zip_map(left, right, CHEAP, T::minimum),
        BinaryOp::BitAnd => zip_map(left, right, CHEAP, T::bitand),
        BinaryOp::BitOr => zip_map(left, right, CHEAP, T::bitor),
        BinaryOp::BitXor => zip_map(left, right, CHEAP, T::bitxor),
        BinaryOp::Pow => zip_map(left, right, COSTLY, T::pow),
        BinaryOp::FloorDivide => zip_map(left, right, COSTLY, T::floor_divide),
        BinaryOp::Remainder => zip_map(left, right, COSTLY, T::remainder),
        BinaryOp::Fmod => zip_map(left, right, COSTLY, T::fmod),
        BinaryOp::ClampMin => zip_map(left, right, CHEAP, at_least_or_nan),
        BinaryOp::ClampMax => zip_map(left, right, CHEAP, at_most_or_nan),
        BinaryOp::ClampMinScalar => zip_map(left, right, CHEAP, at_least),
        BinaryOp::ClampMaxScalar => zip_map(left, right, CHEAP, at_most),
    }
}

// As in `contiguous_values`, each frequent operation gets its own vectorizable loop.
fn broadcast_values<T: Arith>(
    left: &[T],
    right: &[T],
    operation: BinaryOp,
    layout: &BroadcastLayout<'_>,
) -> Result<Vec<T>, TensorError> {
    match operation {
        BinaryOp::Add => broadcast_map(left, right, layout, T::add),
        BinaryOp::Sub => broadcast_map(left, right, layout, T::sub),
        BinaryOp::Mul => broadcast_map(left, right, layout, T::mul),
        BinaryOp::Div => broadcast_map(left, right, layout, T::div),
        BinaryOp::Maximum => broadcast_map(left, right, layout, T::maximum),
        BinaryOp::Minimum => broadcast_map(left, right, layout, T::minimum),
        BinaryOp::BitAnd => broadcast_map(left, right, layout, T::bitand),
        BinaryOp::BitOr => broadcast_map(left, right, layout, T::bitor),
        BinaryOp::BitXor => broadcast_map(left, right, layout, T::bitxor),
        BinaryOp::Pow => broadcast_map(left, right, layout, T::pow),
        BinaryOp::FloorDivide => broadcast_map(left, right, layout, T::floor_divide),
        BinaryOp::Remainder => broadcast_map(left, right, layout, T::remainder),
        BinaryOp::Fmod => broadcast_map(left, right, layout, T::fmod),
        BinaryOp::ClampMin => broadcast_map(left, right, layout, at_least_or_nan),
        BinaryOp::ClampMax => broadcast_map(left, right, layout, at_most_or_nan),
        BinaryOp::ClampMinScalar => broadcast_map(left, right, layout, at_least),
        BinaryOp::ClampMaxScalar => broadcast_map(left, right, layout, at_most),
    }
}

/// Visit the elements of `shape` in row-major order, as runs in which each of the `N` operands
/// moves by a constant step: `visit(offsets, steps, len)`. Dimensions that every operand walks
/// without a jump are joined, so equal shapes and plain numbers take a single run.
fn for_each_run<const N: usize>(
    shape: &[usize],
    strides: [&[usize]; N],
    mut visit: impl FnMut([usize; N], [usize; N], usize),
) {
    if shape.contains(&0) {
        return;
    }
    let mut axes: Vec<(usize, [usize; N])> = Vec::with_capacity(shape.len());
    for (axis, &size) in shape.iter().enumerate().filter(|&(_, &size)| size != 1) {
        let steps = strides.map(|strides| strides[axis]);
        match axes.last_mut() {
            Some((outer_size, outer)) if *outer == steps.map(|step| step * size) => {
                *outer_size *= size;
                *outer = steps;
            }
            _ => axes.push((size, steps)),
        }
    }
    let (len, steps) = axes.pop().unwrap_or((1, [0; N]));
    // A plain loop over the runs of the next dimension is faster than the odometer below.
    let (runs, run_steps) = axes.pop().unwrap_or((1, [0; N]));
    let mut position = vec![0; axes.len()];
    let mut offsets = [0; N];
    loop {
        for run in 0..runs {
            let offsets = std::array::from_fn(|i| offsets[i] + run * run_steps[i]);
            visit(offsets, steps, len);
        }
        // Move to the next position of the outer dimensions, like an odometer.
        let mut axis = axes.len();
        loop {
            if axis == 0 {
                return;
            }
            axis -= 1;
            let (size, strides) = axes[axis];
            position[axis] += 1;
            if position[axis] < size {
                for (offset, stride) in offsets.iter_mut().zip(strides) {
                    *offset += stride;
                }
                break;
            }
            position[axis] = 0;
            for (offset, stride) in offsets.iter_mut().zip(strides) {
                *offset -= stride * (size - 1);
            }
        }
    }
}

/// Like `for_each_run`, but the threads share the work: `visit` appends each run to the part of
/// the new vector that it gets.
fn collect_runs<const N: usize, U: Element>(
    shape: &[usize],
    strides: [&[usize]; N],
    visit: impl Fn(&mut Slots<'_, U>, [usize; N], [usize; N], usize) + Sync,
) -> Result<Vec<U>, TensorError> {
    let len = shape.iter().product();
    // The threads share the first dimension that has more than one position.
    let axis = shape.iter().position(|&size| size != 1);
    let row = axis.map_or(1, |axis| len / shape[axis].max(1));
    collect_rows((len, row), no_output(), CHEAP, |first, output, _| {
        let (mut shape, mut start) = (shape.to_vec(), [0; N]);
        if let Some(axis) = axis {
            shape[axis] = output.len() / row;
            start = strides.map(|strides| first * strides[axis]);
        }
        for_each_run(&shape, strides, |offsets, steps, len| {
            let offsets = std::array::from_fn(|i| start[i] + offsets[i]);
            visit(output, offsets, steps, len);
        });
    })
}

/// The size of the squares in which `gather_flipped` moves a matrix.
const TILE: usize = 8;

/// Copy a view of matrices that are stored column by column, with columns that are `right` apart.
/// It moves square tiles, because reading a whole row would touch as many places as it has
/// elements.
fn gather_flipped<T: Element>(
    input: &[T],
    shape: &[usize],
    strides: &[usize],
    (rows, columns, right): (usize, usize, usize),
) -> Result<Vec<T>, TensorError> {
    let mut output = reserve_zeroed(shape.iter().product())?;
    // The threads share the rows of all matrices, in whole tiles if there are enough of them.
    let unit = if output.len() / columns < 8 * TILE {
        1
    } else {
        TILE
    };
    let size = (&mut output[..], unit * columns);
    for_rows(size, no_output(), CHEAP, |first, mut output, _| {
        let mut position = first * unit;
        while !output.is_empty() {
            // The rows up to the end of a matrix.
            let (mut matrix, mut start) = (position / rows, position % rows);
            let len = ((rows - start) * columns).min(output.len());
            let (part, others) = std::mem::take(&mut output).split_at_mut(len);
            (output, position) = (others, position + len / columns);
            // Where they begin, from the last of the outer dimensions to the first.
            for (size, stride) in shape.iter().zip(strides).rev().skip(2) {
                start += matrix % size * stride;
                matrix /= size;
            }
            for (tile, output) in part.chunks_mut(TILE * columns).enumerate() {
                let input = &input[start + tile * TILE..];
                let whole = match output.len() == TILE * columns {
                    true => columns - columns % TILE,
                    false => 0,
                };
                for column in (0..whole).step_by(TILE) {
                    let mut square = [[input[0]; TILE]; TILE];
                    for (index, line) in square.iter_mut().enumerate() {
                        line.copy_from_slice(&input[(column + index) * right..][..TILE]);
                    }
                    for (row, output) in output.chunks_exact_mut(columns).enumerate() {
                        let output = output[column..column + TILE].iter_mut();
                        output.zip(&square).for_each(|(to, line)| *to = line[row]);
                    }
                }
                for (row, output) in output.chunks_exact_mut(columns).enumerate() {
                    for (column, to) in output.iter_mut().enumerate().skip(whole) {
                        *to = input[row + column * right];
                    }
                }
            }
        }
    });
    Ok(output)
}

/// Apply `function` to each pair of broadcast operand elements, in output order.
pub(super) fn broadcast_map<T: Element, U: Element>(
    left: &[T],
    right: &[T],
    layout: &BroadcastLayout<'_>,
    function: impl Fn(T, T) -> U + Copy + Sync,
) -> Result<Vec<U>, TensorError> {
    let strides = [layout.left_strides, layout.right_strides];
    collect_runs(layout.shape, strides, |data, [l, r], steps, len| {
        match steps {
            [1, 1] => {
                let pairs = left[l..l + len].iter().zip(&right[r..r + len]);
                data.extend(pairs.map(move |(&x, &y)| function(x, y)))
            }
            [1, 0] => {
                let y = right[r];
                data.extend(left[l..l + len].iter().map(move |&x| function(x, y)))
            }
            [0, 1] => {
                let x = left[l];
                data.extend(right[r..r + len].iter().map(move |&y| function(x, y)))
            }
            [a, b] => data.extend((0..len).map(|i| function(left[l + i * a], right[r + i * b]))),
        };
    })
}

fn where_values<T: Element>(
    condition: &[bool],
    input: &[T],
    other: &[T],
    shape: &[usize],
    strides: &[Vec<usize>; 3],
) -> Result<Vec<T>, TensorError> {
    let strides = strides.each_ref().map(Vec::as_slice);
    collect_runs(
        shape,
        strides,
        |data, [c, i, o], [by_c, by_i, by_o], len| {
            // Without a branch, which random masks make slow.
            let choose = std::hint::select_unpredictable::<T>;
            if (by_c, by_i.max(by_o)) != (1, 1) {
                data.extend((0..len).map(|index| {
                    let (yes, no) = (input[i + index * by_i], other[o + index * by_o]);
                    choose(condition[c + index * by_c], yes, no)
                }));
                return;
            }
            // Steps are 0 or 1 here. Each loop below compiles to vector instructions.
            let condition = condition[c..c + len].iter();
            let (inputs, others) = (&input[i..], &other[o..]);
            match (by_i, by_o) {
                (1, 1) => {
                    data.extend(
                        condition
                            .zip(&inputs[..len])
                            .zip(&others[..len])
                            .map(move |((&c, &yes), &no)| choose(c, yes, no)),
                    );
                }
                (1, _) => {
                    let no = others[0];
                    data.extend(
                        condition
                            .zip(&inputs[..len])
                            .map(move |(&c, &yes)| choose(c, yes, no)),
                    );
                }
                _ => {
                    let yes = inputs[0];
                    data.extend(
                        condition
                            .zip(&others[..len])
                            .map(move |(&c, &no)| choose(c, yes, no)),
                    );
                }
            }
        },
    )
}

fn compare_values<T: Arith>(
    left: &[T],
    right: &[T],
    comparison: Comparison,
    layout: Option<&BroadcastLayout<'_>>,
) -> Result<Vec<bool>, TensorError> {
    fn run<T: Arith>(
        left: &[T],
        right: &[T],
        layout: Option<&BroadcastLayout<'_>>,
        compare: impl Fn(T, T) -> bool + Copy + Sync,
    ) -> Result<Vec<bool>, TensorError> {
        if let Some(layout) = layout {
            return broadcast_map(left, right, layout, compare);
        }
        zip_map(left, right, CHEAP, compare)
    }
    // Choosing the comparison outside the loop lets the compiler vectorize each one. As in IEEE
    // 754, NaN is unequal to everything and unordered, and -0.0 == +0.0.
    match comparison {
        Comparison::Eq => run(left, right, layout, |x, y| x == y),
        Comparison::Ne => run(left, right, layout, |x, y| x != y),
        Comparison::Lt => run(left, right, layout, |x, y| x < y),
        Comparison::Le => run(left, right, layout, |x, y| x <= y),
        Comparison::Gt => run(left, right, layout, |x, y| x > y),
        Comparison::Ge => run(left, right, layout, |x, y| x >= y),
    }
}

/// Run a generic kernel on two storages that share a dtype, keeping that dtype.
macro_rules! same_dtype {
    ($left:expr, $right:expr, ($l:ident, $r:ident) => $body:expr) => {
        // The operands are in `DType::wide`.
        match ($left, $right) {
            (Storage::Cpu(CpuData::Bool($l)), Storage::Cpu(CpuData::Bool($r))) => {
                Ok(Storage::Cpu(CpuData::Bool($body)))
            }
            (Storage::Cpu(CpuData::Int64($l)), Storage::Cpu(CpuData::Int64($r))) => {
                Ok(Storage::Cpu(CpuData::Int64($body)))
            }
            (Storage::Cpu(CpuData::Float32($l)), Storage::Cpu(CpuData::Float32($r))) => {
                Ok(Storage::Cpu(CpuData::Float32($body)))
            }
            (Storage::Cpu(CpuData::Float64($l)), Storage::Cpu(CpuData::Float64($r))) => {
                Ok(Storage::Cpu(CpuData::Float64($body)))
            }
            (Storage::Cpu(CpuData::Complex64($l)), Storage::Cpu(CpuData::Complex64($r))) => {
                Ok(Storage::Cpu(CpuData::Complex64($body)))
            }
            (Storage::Cpu(CpuData::Complex128($l)), Storage::Cpu(CpuData::Complex128($r))) => {
                Ok(Storage::Cpu(CpuData::Complex128($body)))
            }
            _ => Err(TensorError("Binary operands must share a dtype".into())),
        }
    };
}

/// Run a generic kernel that only moves values on the vectors of two `CpuData` of one dtype.
macro_rules! same_values {
    (@ $pair:expr, ($l:ident, $r:ident) => $body:expr, $error:expr; $($dtype:ident)*) => {
        match $pair {
            $((CpuData::$dtype($l), CpuData::$dtype($r)) => $body,)*
            _ => return Err(TensorError($error.into())),
        }
    };
    ($pair:expr, ($l:ident, $r:ident) => $body:expr, $error:expr) => {
        with_dtypes!(same_values!($pair, ($l, $r) => $body, $error))
    };
}

/// Interleave `outer` rounds of one block from each part, of that part's block length.
fn concat_values<T: Element>(
    parts: &[(Arc<Storage>, usize)],
    outer: usize,
    len: usize,
) -> Result<Vec<T>, TensorError> {
    let parts = parts
        .iter()
        .map(|(storage, block)| storage.cpu_values::<T>().map(|values| (values, *block)))
        .collect::<Option<Vec<_>>>()
        .ok_or_else(|| TensorError("Concatenated storages must share a dtype".into()))?;
    if outer == 1 {
        // The threads share the only row.
        return collect_rows((len, 1), no_output(), CHEAP, |mut start, data, _| {
            for &(values, block) in &parts {
                let from = start.min(block);
                let to = block.min(from + data.len());
                data.extend(values[from..to].iter().copied());
                start -= from;
            }
        });
    }
    collect_rows(
        (len, len / outer.max(1)),
        no_output(),
        CHEAP,
        |first, data, _| {
            for round in first.. {
                if data.len() == 0 {
                    break;
                }
                for &(values, block) in &parts {
                    data.extend(values[round * block..(round + 1) * block].iter().copied());
                }
            }
        },
    )
}

impl Storage {
    /// Join `parts`, all of `dtype`, as `outer` rounds of one block from each part.
    pub fn concat(
        parts: &[(Arc<Self>, usize)],
        dtype: DType,
        outer: usize,
        len: usize,
    ) -> Result<Self, TensorError> {
        let data = for_dtype!(dtype, T => T::wrap(concat_values(parts, outer, len)?));
        Ok(Self::Cpu(data))
    }

    /// The same values in `DType::wide`, or None if this is already their dtype.
    pub fn widened(&self) -> Result<Option<Self>, TensorError> {
        let dtype = self.dtype();
        if dtype.is_barebones() {
            return Err(TensorError(format!(
                "this operation is not implemented for '{}'",
                dtype.torch_name()
            )));
        }
        (dtype.wide() != dtype)
            .then(|| self.cast(dtype.wide()))
            .transpose()
    }

    pub fn from_host<T: Element>(data: Vec<T>, device: Device) -> Self {
        match device {
            Device::Cpu => Self::Cpu(T::wrap(data)),
        }
    }

    pub fn zeros(device: Device, len: usize, dtype: DType) -> Result<Self, TensorError> {
        match device {
            Device::Cpu => Ok(Self::Cpu(CpuData::zeros(dtype, len)?)),
        }
    }

    pub fn filled<T: Element>(device: Device, len: usize, value: T) -> Result<Self, TensorError> {
        let mut data = reserve(len)?;
        data.resize(len, value);
        Ok(Self::from_host(data, device))
    }

    pub fn device(&self) -> Device {
        match self {
            Self::Cpu(_) => Device::Cpu,
        }
    }

    pub fn dtype(&self) -> DType {
        match self {
            Self::Cpu(data) => data.dtype(),
        }
    }

    pub fn len(&self) -> usize {
        match self {
            Self::Cpu(data) => each!(data, values => values.len()),
        }
    }

    pub fn cpu_values<T: Element>(&self) -> Option<&[T]> {
        match self {
            Self::Cpu(data) => T::view(data),
        }
    }

    /// Short value listing for `repr`; floats are shortened only when truncated.
    pub fn preview(&self) -> String {
        match self {
            Self::Cpu(CpuData::Float32(values)) if values.len() <= 8 => format!("{values:?}"),
            Self::Cpu(CpuData::Float32(values)) => preview(values, |value| format!("{value:.4}")),
            Self::Cpu(CpuData::Float64(values)) => preview(values, |value| format!("{value:?}")),
            Self::Cpu(data) => each!(data, values => preview(values, |value| format!("{value:?}"))),
        }
    }

    /// Complex numbers as their parts, or the reverse, in the same memory.
    fn retyped(self) -> Self {
        let Self::Cpu(data) = self;
        Self::Cpu(match data {
            CpuData::Float16(values) => CpuData::Complex32(joined(values)),
            CpuData::Float32(values) => CpuData::Complex64(joined(values)),
            CpuData::Float64(values) => CpuData::Complex128(joined(values)),
            CpuData::Complex32(values) => CpuData::Float16(parted(values)),
            CpuData::Complex64(values) => CpuData::Float32(parted(values)),
            CpuData::Complex128(values) => CpuData::Float64(parted(values)),
            other => other,
        })
    }

    /// The sizes of complex numbers.
    fn sizes(&self) -> Result<Self, TensorError> {
        Ok(Self::Cpu(match self {
            Self::Cpu(CpuData::Complex64(z)) => CpuData::Float32(convert(z, COSTLY, |z| {
                // In float64, which is faster than avoiding an overflow.
                let (re, im) = (f64::from(z.re), f64::from(z.im));
                let size = (re * re + im * im).sqrt();
                if z.re.is_infinite() || z.im.is_infinite() {
                    f32::INFINITY
                } else {
                    size as f32
                }
            })?),
            Self::Cpu(CpuData::Complex128(z)) => {
                CpuData::Float64(convert(z, COSTLY, Complex128::size)?)
            }
            _ => {
                return self
                    .cast(self.dtype().wide())?
                    .sizes()?
                    .cast(self.dtype().real());
            }
        }))
    }

    /// The angles of complex numbers.
    pub fn angles(&self) -> Result<Self, TensorError> {
        Ok(Self::Cpu(match self {
            Self::Cpu(CpuData::Complex64(z)) => {
                CpuData::Float32(convert(z, COSTLY, Complex64::angle)?)
            }
            Self::Cpu(CpuData::Complex128(z)) => {
                CpuData::Float64(convert(z, COSTLY, Complex128::angle)?)
            }
            Self::Cpu(CpuData::Complex32(_)) => {
                return self.cast(DType::Complex64)?.angles()?.cast(DType::Float16);
            }
            _ => return Err(TensorError("only complex numbers have an angle".into())),
        }))
    }

    /// `function` of complex numbers, computed with parts of 64 bits.
    pub fn map_complex(
        &self,
        function: impl Fn(Complex128) -> Complex128 + Copy + Sync,
    ) -> Result<Self, TensorError> {
        Ok(Self::Cpu(match self {
            Self::Cpu(CpuData::Complex64(z)) => {
                CpuData::Complex64(convert(z, COSTLY, |z| function(z.wide()).narrow())?)
            }
            Self::Cpu(CpuData::Complex128(z)) => CpuData::Complex128(convert(z, COSTLY, function)?),
            _ => {
                let wide = self.cast(DType::Complex64)?;
                return wide.map_complex(function)?.cast(self.dtype());
            }
        }))
    }

    /// Convert every element to `dtype`, always returning new storage. Nothing may lose the
    /// imaginary parts by accident, so that is an error, except for whether numbers are 0.
    pub fn cast(&self, dtype: DType) -> Result<Self, TensorError> {
        if self.dtype().is_complex() && !dtype.is_complex() && dtype != DType::Bool {
            return Err(TensorError(format!(
                "this operation is not implemented for '{}': it would lose the imaginary part",
                self.dtype().torch_name()
            )));
        }
        match self {
            Self::Cpu(data) => Ok(Self::Cpu(
                each!(data, values => cast_values(values, dtype)?),
            )),
        }
    }

    pub fn unary(&self, operation: UnaryOp) -> Result<Self, TensorError> {
        // Rounding changes no whole number, and is all that PyTorch has for the unsigned ones.
        let rounds = matches!(operation, UnaryOp::Floor | UnaryOp::Ceil | UnaryOp::Round);
        if rounds
            && !(self.dtype().is_float()
                || self.dtype().is_complex()
                || self.dtype() == DType::Bool)
        {
            return self.slice(0, self.len());
        }
        if self.dtype().is_complex() {
            // The simple ones keep their type, which is faster.
            return match (operation, self) {
                (UnaryOp::Abs, _) => self.sizes(),
                (UnaryOp::Conj, Self::Cpu(CpuData::Complex64(z))) => {
                    Ok(Self::Cpu(CpuData::Complex64(convert(z, CHEAP, |z| {
                        z.conj()
                    })?)))
                }
                (UnaryOp::Neg | UnaryOp::Square, _) => {
                    Ok(calculate!(self, input => unary_values(input, operation)?))
                }
                _ => {
                    let function = complex::unary(operation).ok_or_else(|| {
                        TensorError(format!(
                            "\"{}\" not implemented for '{}'",
                            format!("{operation:?}").to_lowercase(),
                            self.dtype().torch_name()
                        ))
                    })?;
                    self.map_complex(function)
                }
            };
        }
        Ok(calculate!(self, input => unary_values(input, operation)?))
    }

    pub fn reduce(&self, operation: ReduceOp) -> Result<Self, TensorError> {
        Ok(calculate!(self, input => vec![operation.apply(input)?]))
    }

    /// A new storage holding the `len` elements from `start`.
    pub fn slice(&self, start: usize, len: usize) -> Result<Self, TensorError> {
        Ok(keep_dtype!(self, input => {
            let input = &input[start..start + len];
            collect_rows((len, 1), no_output(), CHEAP, |first, output, _| {
                output.extend(input[first..first + output.len()].iter().copied());
            })?
        }))
    }

    /// The values themselves if nothing else has them, or else a copy.
    pub fn take(this: Arc<Self>) -> Result<Self, TensorError> {
        Arc::try_unwrap(this).or_else(|shared| shared.slice(0, shared.len()))
    }

    /// The elements of a view, in row-major order.
    pub fn gather_view(
        &self,
        start: usize,
        shape: &[usize],
        strides: &[usize],
    ) -> Result<Self, TensorError> {
        Ok(keep_dtype!(self, input => {
            if let [.., rows, columns] = *shape
                && let [.., 1, right] = *strides
                && rows >= TILE
                && right > 1
                && shape.iter().product::<usize>() > 0
            {
                return Ok(Self::from_host(
                    gather_flipped(&input[start..], shape, strides, (rows, columns, right))?,
                    Device::Cpu,
                ));
            }
            collect_runs(shape, [strides], |output, [offset], [step], len| {
                let from = start + offset;
                match step {
                    0 => output.extend(std::iter::repeat_n(input[from], len)),
                    1 => output.extend(input[from..from + len].iter().copied()),
                    _ => output.extend((0..len).map(|index| input[from + index * step])),
                };
            })?
        }))
    }

    /// Write `values`, whose strides broadcast them to `shape`, to the elements of a view.
    pub fn scatter_view(
        &mut self,
        start: usize,
        shape: &[usize],
        strides: &[usize],
        values: &Self,
        value_strides: &[usize],
    ) -> Result<(), TensorError> {
        let (Self::Cpu(output), Self::Cpu(values)) = (self, values);
        macro_rules! write {
            ($output:expr, $values:expr) => {
                for_each_run(
                    shape,
                    [strides, value_strides],
                    |[to, from], [by, step], len| {
                        let to = start + to;
                        if (by, step) == (1, 1) {
                            $output[to..to + len].copy_from_slice(&$values[from..from + len]);
                        } else {
                            (0..len).for_each(|i| $output[to + i * by] = $values[from + i * step]);
                        }
                    },
                )
            };
        }
        same_values!((output, values), (o, v) => write!(o, v), "Assigned values must share a dtype");
        Ok(())
    }

    /// A new storage holding the elements at `offsets`, in order.
    pub fn gather(&self, offsets: &[usize]) -> Result<Self, TensorError> {
        Ok(keep_dtype!(self, input => {
            convert_all(offsets, COSTLY, |offset| input[offset])?
        }))
    }

    /// The values of the product of two sparse matrices with the values `self` and `right`, how many
    /// each row of `factors` has, and their columns.
    #[cfg(feature = "python")]
    pub fn sparse_product(
        &self,
        right: &Self,
        factors: &Factors<'_>,
    ) -> Result<(Self, Vec<usize>, Vec<i64>), TensorError> {
        let (counts, columns);
        let right = right.cast(right.dtype().wide())?;
        let values = calculate!(self, left => {
            let right = right.cpu_values().ok_or_else(not_wide)?;
            let values;
            (values, counts, columns) = sparse_product(left, right, factors)?;
            values
        });
        Ok((values, counts, columns))
    }

    /// The elements at `places`. None if one of them is out of range.
    pub fn gather_places(&self, places: &Places) -> Result<Option<Self>, TensorError> {
        Ok(Some(keep_dtype!(self, input => {
            let Some(output) = places.read(input)? else {
                return Ok(None);
            };
            output
        })))
    }

    /// The reverse of `gather_places`: `len` zeros, to which the elements of `self` are added.
    pub fn add_places(&self, places: &Places, len: usize) -> Result<Self, TensorError> {
        Ok(calculate!(self, values => places.add(values, len)?))
    }

    /// The sums of all elements up to each one along an axis of `len` elements, `inner` places
    /// apart; from the end if `reverse`.
    pub fn cumsum(&self, len: usize, inner: usize, reverse: bool) -> Result<Self, TensorError> {
        /// Adds up in a wider type `S`, as PyTorch does.
        fn compute<T: Element, S: Copy + Default>(
            input: &[T],
            (len, inner): (usize, usize),
            reverse: bool,
            add: impl Fn(S, T) -> S + Sync,
            narrow: impl Fn(S) -> T + Sync,
        ) -> Result<Vec<T>, TensorError> {
            let block = len * inner;
            let mut output = reserve_zeroed(input.len())?;
            for_rows(
                (&mut output, block),
                no_output(),
                CHEAP,
                |first, output, _| {
                    let mut sums = vec![S::default(); inner];
                    let blocks = input[first * block..].chunks_exact(block);
                    for (output, input) in output.chunks_exact_mut(block).zip(blocks) {
                        if inner == 1 {
                            // A single sum can stay in a register.
                            let mut sum = S::default();
                            let step = |(output, &x): (&mut T, &T)| {
                                sum = add(sum, x);
                                *output = narrow(sum);
                            };
                            let pairs = output.iter_mut().zip(input);
                            if reverse {
                                pairs.rev().for_each(step);
                            } else {
                                pairs.for_each(step);
                            }
                            continue;
                        }
                        sums.fill(S::default());
                        for index in 0..len {
                            let row = if reverse { len - 1 - index } else { index } * inner;
                            let (output, input) =
                                (&mut output[row..][..inner], &input[row..][..inner]);
                            for ((output, &x), sum) in output.iter_mut().zip(input).zip(&mut sums) {
                                *sum = add(*sum, x);
                                *output = narrow(*sum);
                            }
                        }
                    }
                },
            );
            Ok(output)
        }
        if let Some(wide) = self.widened()? {
            return wide.cumsum(len, inner, reverse)?.cast(self.dtype());
        }
        let (Self::Cpu(input), sizes) = (self, (len, inner));
        Ok(Self::Cpu(match input {
            CpuData::Float32(input) => {
                let add = |sum: f64, x| sum + f64::from(x);
                CpuData::Float32(compute(input, sizes, reverse, add, |sum| sum as f32)?)
            }
            CpuData::Float64(input) => CpuData::Float64(compute(
                input,
                sizes,
                reverse,
                |sum: f64, x| sum + x,
                |x| x,
            )?),
            CpuData::Int64(input) => {
                CpuData::Int64(compute(input, sizes, reverse, i64::wrapping_add, |x| x)?)
            }
            CpuData::Complex64(input) => {
                let add = |sum: Complex128, x: Complex64| sum.plus(x.wide());
                let narrow = Complex128::narrow;
                CpuData::Complex64(compute(input, sizes, reverse, add, narrow)?)
            }
            CpuData::Complex128(input) => {
                CpuData::Complex128(compute(input, sizes, reverse, Complex128::plus, |x| x)?)
            }
            _ => return Err(TensorError("cumsum needs numbers".into())),
        }))
    }

    /// Write the elements of `values` at `value_offsets`, repeating them, to `offsets` in order.
    pub fn scatter(
        &mut self,
        offsets: &[usize],
        values: &Self,
        value_offsets: &[usize],
    ) -> Result<(), TensorError> {
        fn write<T: Copy>(output: &mut [T], offsets: &[usize], values: &[T], from: &[usize]) {
            for (&offset, &source) in offsets.iter().zip(from.iter().cycle()) {
                output[offset] = values[source];
            }
        }
        let (Self::Cpu(output), Self::Cpu(values)) = (self, values);
        same_values!(
            (output, values), (o, v) => write(o, offsets, v, value_offsets),
            "Assigned values must share a dtype"
        );
        Ok(())
    }

    /// Add the elements of `other` that begin at `start` and are `strides` apart, 0 to repeat
    /// them, to this contiguous storage of the given `shape`.
    pub fn add_in_place(
        &mut self,
        (other, start): (&Self, usize),
        shape: &[usize],
        strides: &[usize],
    ) -> Result<(), TensorError> {
        fn add<T: Arith>(
            output: &mut [T],
            (other, start): (&[T], usize),
            shape: &[usize],
            strides: [&[usize]; 2],
        ) {
            // The threads share the first dimension that has more than one position.
            let axis = shape.iter().position(|&size| size != 1);
            let row = axis.map_or(1, |axis| output.len() / shape[axis].max(1));
            for_rows((output, row), no_output(), CHEAP, |first, output, _| {
                let (mut shape, mut start) = (shape.to_vec(), start);
                if let Some(axis) = axis {
                    shape[axis] = output.len() / row;
                    start += first * strides[1][axis];
                }
                for_each_run(&shape, strides, |[to, from], steps, len| {
                    let output = &mut output[to..to + len];
                    let from = start + from;
                    match steps[1] {
                        0 => {
                            let value = other[from];
                            output.iter_mut().for_each(move |sum| *sum = sum.add(value));
                        }
                        1 => {
                            let pairs = output.iter_mut().zip(&other[from..from + len]);
                            pairs.for_each(|(sum, &value)| *sum = sum.add(value));
                        }
                        step => {
                            let pairs = output.iter_mut().zip(other[from..].iter().step_by(step));
                            pairs.for_each(|(sum, &value)| *sum = sum.add(value));
                        }
                    }
                });
            });
        }
        if let (Some(mut wide), Some(others)) = (self.widened()?, other.widened()?) {
            wide.add_in_place((&others, start), shape, strides)?;
            *self = wide.cast(self.dtype())?;
            return Ok(());
        }
        let (_, own) = crate::layout(shape)?;
        let strides = [&own[..], strides];
        let (Self::Cpu(output), Self::Cpu(other)) = (self, other);
        match (output, other) {
            (CpuData::Bool(o), CpuData::Bool(v)) => add(o, (v, start), shape, strides),
            (CpuData::Int64(o), CpuData::Int64(v)) => add(o, (v, start), shape, strides),
            (CpuData::Float32(o), CpuData::Float32(v)) => add(o, (v, start), shape, strides),
            (CpuData::Float64(o), CpuData::Float64(v)) => add(o, (v, start), shape, strides),
            (CpuData::Complex64(o), CpuData::Complex64(v)) => add(o, (v, start), shape, strides),
            (CpuData::Complex128(o), CpuData::Complex128(v)) => add(o, (v, start), shape, strides),
            _ => return Err(TensorError("Added values must share a dtype".into())),
        }
        Ok(())
    }

    /// The convolution of images with `filters` that see all channels, a matrix (filters, elements)
    /// stored row by row. None if `take_windows` and `matmul` are the way to do it.
    pub fn convolve(
        &self,
        filters: &Self,
        windows: &Windows,
        groups: usize,
    ) -> Result<Option<Self>, TensorError> {
        let elements = windows.image[0] / groups * windows.kernel[0] * windows.kernel[1];
        let sizes = [
            windows.batch,
            elements,
            windows.output[0],
            windows.output[1],
        ];
        // `matmul` has another way for a few columns, which rounds differently.
        if !products::available()
            || sizes.contains(&0)
            || windows.output[0].saturating_mul(windows.output[1]) < 4
        {
            return Ok(None);
        }
        // Packing is too much work for a few filters. Accelerate cannot read tiles, and it is only
        // slow for many small products.
        let few = filters.len() / groups < products::ROWS * elements;
        let fits = match (few, groups) {
            (_, 1) => cfg!(not(target_os = "macos")),
            (few, _) => few,
        };
        if !fits {
            return Ok(None);
        }
        // Large steps over a lot of padding: the zeros would need more memory than the patches.
        let [rows, columns] = windows.span();
        let [_, height, width] = windows.image;
        let most = 4 * (height * width + windows.output[0] * windows.output[1]);
        if rows.checked_mul(columns).is_none_or(|pixels| pixels > most) {
            return Ok(None);
        }
        Ok(match (self, filters) {
            (Self::Cpu(CpuData::Float32(input)), Self::Cpu(CpuData::Float32(filters))) => Some(
                CpuData::Float32(windows.convolve(input, filters, groups, few)?),
            ),
            (Self::Cpu(CpuData::Float64(input)), Self::Cpu(CpuData::Float64(filters))) => Some(
                CpuData::Float64(windows.convolve(input, filters, groups, few)?),
            ),
            _ => None,
        }
        .map(Self::Cpu))
    }

    /// The patches of the images at all positions of `windows`, with zeros for the padding.
    pub fn take_windows(&self, windows: &Windows) -> Result<Self, TensorError> {
        let [channels, ..] = windows.image;
        let sizes = [&windows.output[..], &windows.kernel].concat();
        let len = windows.batch * channels * sizes.iter().product::<usize>();
        Ok(keep_dtype!(self, input => {
            let mut patches = reserve_zeroed(len)?;
            let (image, patch) = (windows.image.iter().product::<usize>(), len / windows.batch.max(1));
            for_rows((&mut patches, patch), no_output(), CHEAP, |first, patches, _| {
                let input = &input[first * image..];
                windows.images(patches.len() / patch).for_each_row(|from, to, len, step| {
                    let patches = &mut patches[to..to + len];
                    if step == 1 {
                        patches.copy_from_slice(&input[from..from + len]);
                    } else {
                        let pixels = input[from..].iter().step_by(step);
                        patches.iter_mut().zip(pixels).for_each(|(to, &pixel)| *to = pixel);
                    }
                });
            });
            patches
        }))
    }

    /// The largest element under the window at each position, and its offset in `self`: the first
    /// of equal ones, and the last NaN before all others, as in PyTorch. The images have one
    /// channel, and every position covers at least one pixel.
    pub fn largest_in_windows(&self, windows: &Windows) -> Result<(Self, Vec<usize>), TensorError> {
        /// Compare one element of the window at many positions. `which` is as wide as f32, so
        /// that both fit the same vector instructions.
        #[inline(always)]
        fn keep_better<T: Arith>(
            best: &mut [T],
            which: &mut [u32],
            pixels: impl Iterator<Item = T>,
            element: u32,
        ) {
            for ((best, which), x) in best.iter_mut().zip(which).zip(pixels) {
                let better = (x > *best) | is_nan(&x) | (*which == u32::MAX);
                // Without a branch, which random numbers make slow.
                *best = std::hint::select_unpredictable(better, x, *best);
                *which = std::hint::select_unpredictable(better, element, *which);
            }
        }
        fn compute<T: Arith>(
            input: &[T],
            windows: &Windows,
            which: &mut [u32],
        ) -> Result<Vec<T>, TensorError> {
            let mut output = reserve_zeroed::<T>(which.len())?;
            let positions = windows.output[0] * windows.output[1];
            let elements = windows.kernel[0] * windows.kernel[1];
            let pixels = windows.image.iter().product::<usize>();
            let outputs = ((&mut output[..], positions), (which, positions));
            for_rows(outputs.0, outputs.1, COSTLY, |first, output, which| {
                let input = &input[first * pixels..];
                windows
                    .images(output.len() / positions)
                    .for_each_row(|pixel, patch, len, step| {
                        let (row, position) = (patch / positions, patch % positions);
                        let (image, element) = (row / elements, (row % elements) as u32);
                        let to = image * positions + position;
                        let (best, which) = (&mut output[to..to + len], &mut which[to..to + len]);
                        let pixels = &input[pixel..pixel + (len - 1) * step + 1];
                        match step {
                            1 => keep_better(best, which, pixels.iter().copied(), element),
                            2 => {
                                // The last pixel has no neighbour that is skipped.
                                let (pairs, last) = pixels.as_chunks::<2>();
                                let (best, best_last) = best.split_at_mut(pairs.len());
                                let (which, which_last) = which.split_at_mut(pairs.len());
                                keep_better(best, which, pairs.iter().map(|pair| pair[0]), element);
                                keep_better(best_last, which_last, last.iter().copied(), element);
                            }
                            _ => keep_better(
                                best,
                                which,
                                pixels.iter().step_by(step).copied(),
                                element,
                            ),
                        }
                    });
            });
            Ok(output)
        }
        let ([_, height, width], [_, columns]) = (windows.image, windows.output);
        let (kernel, [down, right]) = (windows.kernel, windows.stride);
        if kernel[0].saturating_mul(kernel[1]) >= u32::MAX as usize {
            return Err(TensorError("the pooling window is too large".into()));
        }
        let len = windows.batch * windows.output[0] * columns;
        let mut which = reserve(len)?;
        which.resize(len, u32::MAX);
        let output = calculate!(self, input => compute(input, windows, &mut which)?);
        let mut offsets = reserve(len)?;
        for (row, which) in which.chunks_exact(columns).enumerate() {
            let (image, top) = (row / windows.output[0], row % windows.output[0] * down);
            offsets.extend(which.iter().enumerate().map(|(column, &element)| {
                let element = element as usize;
                let row = top + element / kernel[1] - windows.padding[0];
                let column = column * right + element % kernel[1] - windows.padding[1];
                (image * height + row) * width + column
            }));
        }
        Ok((output, offsets))
    }

    /// The reverse of `take_windows`: images in which every pixel is the sum of its copies.
    pub fn add_windows(&self, windows: &Windows) -> Result<Self, TensorError> {
        let len = windows.batch * windows.image.iter().product::<usize>();
        Ok(calculate!(self, patches => {
            let mut images = reserve_zeroed(len)?;
            let (image, patch) = (len / windows.batch.max(1), patches.len() / windows.batch.max(1));
            for_rows((&mut images, image), no_output(), CHEAP, |first, images, _| {
                let patches = &patches[first * patch..];
                windows.images(images.len() / image).for_each_row(|to, from, len, step| {
                    let patches = &patches[from..from + len];
                    let add = |(sum, &value): (&mut _, &_)| *sum = Arith::add(*sum, value);
                    if step == 1 {
                        images[to..to + len].iter_mut().zip(patches).for_each(add);
                    } else {
                        images[to..].iter_mut().step_by(step).zip(patches).for_each(add);
                    }
                });
            });
            images
        }))
    }

    /// Images whose size changes as `resizing` says.
    pub fn resize(&self, resizing: &Resizing) -> Result<Self, TensorError> {
        fn compute<T: Arith>(input: &[T], resizing: &Resizing) -> Result<Vec<T>, TensorError> {
            let Resizing {
                image: [height, width],
                rows,
                columns,
                mixed,
            } = resizing;
            let len = input.len() / (height * width) * rows.len() * columns.len();
            let mut output = reserve_zeroed(len)?;
            let columns = shares::<T>(columns)?;
            for_rows(
                (&mut output, columns.len()),
                no_output(),
                CHEAP,
                |first, output, _| {
                    let mut buffer = vec![T::ZERO; if mixed[0] { *width } else { 0 }];
                    for (index, output) in (first..).zip(output.chunks_exact_mut(columns.len())) {
                        let (image, row) = (index / rows.len(), &rows[index % rows.len()]);
                        let pixels =
                            |row: usize| &input[(image * height + row) * width..][..*width];
                        let mut line = pixels(row.low);
                        if mixed[0] {
                            let (a, b) = (rounded(1.0 - row.share), rounded(row.share));
                            let pairs = line.iter().zip(pixels(row.high));
                            let mixes = buffer.iter_mut().zip(pairs);
                            mixes.for_each(|(to, (&low, &high))| *to = low.mul(a).add(high.mul(b)));
                            line = &buffer;
                        }
                        let output = output.iter_mut().zip(&columns);
                        if mixed[1] {
                            output.for_each(|(to, &(low, high, a, b))| {
                                *to = line[low].mul(a).add(line[high].mul(b));
                            });
                        } else {
                            output.for_each(|(to, &(low, ..))| *to = line[low]);
                        }
                    }
                },
            );
            Ok(output)
        }
        Ok(calculate!(self, input => compute(input, resizing)?))
    }

    /// The gradient of `resize`: each pixel gets its shares of the gradients of the results.
    pub fn resize_gradient(&self, resizing: &Resizing) -> Result<Self, TensorError> {
        fn compute<T: Arith>(input: &[T], resizing: &Resizing) -> Result<Vec<T>, TensorError> {
            let Resizing {
                image: [height, width],
                rows,
                columns,
                mixed,
            } = resizing;
            let result = rows.len() * columns.len();
            let mut output = reserve_zeroed(input.len() / result * height * width)?;
            let columns = shares::<T>(columns)?;
            let grain = (CHEAP.saturating_mul(height * width) / result).max(1);
            for_rows(
                (&mut output, height * width),
                no_output(),
                grain,
                |first, output: &mut [T], _| {
                    let mut line = vec![T::ZERO; *width];
                    let images = input[first * result..].chunks_exact(result);
                    for (output, input) in output.chunks_exact_mut(height * width).zip(images) {
                        for (row, input) in rows.iter().zip(input.chunks_exact(columns.len())) {
                            line.fill(T::ZERO);
                            let input = input.iter().zip(&columns);
                            if mixed[1] {
                                input.for_each(|(&value, &(low, high, a, b))| {
                                    line[low] = line[low].add(value.mul(a));
                                    line[high] = line[high].add(value.mul(b));
                                });
                            } else {
                                input.for_each(|(&value, &(low, ..))| {
                                    line[low] = line[low].add(value)
                                });
                            }
                            let mut add = |row: usize, share: T| {
                                let pixels = output[row * width..][..*width].iter_mut().zip(&line);
                                pixels.for_each(|(to, &value)| *to = to.add(value.mul(share)));
                            };
                            if mixed[0] {
                                add(row.low, rounded(1.0 - row.share));
                                add(row.high, rounded(row.share));
                            } else {
                                add(row.low, T::ONE);
                            }
                        }
                    }
                },
            );
            Ok(output)
        }
        Ok(calculate!(self, input => compute(input, resizing)?))
    }

    /// Add each of `values` to the element at its offset, which may repeat.
    pub fn scatter_add(&mut self, offsets: &[usize], values: &Self) -> Result<(), TensorError> {
        fn add<T: Arith>(output: &mut [T], offsets: &[usize], values: &[T]) {
            for (&offset, &value) in offsets.iter().zip(values) {
                output[offset] = output[offset].add(value);
            }
        }
        if let (Some(mut wide), Some(values)) = (self.widened()?, values.widened()?) {
            wide.scatter_add(offsets, &values)?;
            *self = wide.cast(self.dtype())?;
            return Ok(());
        }
        let (Self::Cpu(output), Self::Cpu(values)) = (self, values);
        match (output, values) {
            (CpuData::Float32(o), CpuData::Float32(v)) => add(o, offsets, v),
            (CpuData::Float64(o), CpuData::Float64(v)) => add(o, offsets, v),
            (CpuData::Complex64(o), CpuData::Complex64(v)) => add(o, offsets, v),
            (CpuData::Complex128(o), CpuData::Complex128(v)) => add(o, offsets, v),
            _ => return Err(TensorError("Added values must share a float dtype".into())),
        }
        Ok(())
    }

    /// For every element, the product of the other elements in its group of `len`, which are
    /// `inner` apart. Multiplies the products before and after it, so zeros are no problem.
    /// Like PyTorch's `cumprod`, float32 keeps the running products in float64.
    pub fn products_of_others(&self, len: usize, inner: usize) -> Result<Self, TensorError> {
        fn products<T: Arith, W: Arith>(
            input: &[T],
            len: usize,
            inner: usize,
            widen: impl Fn(T) -> W,
            round: impl Fn(W) -> T,
        ) -> Result<Vec<T>, TensorError> {
            let mut output = reserve(input.len())?;
            output.resize(input.len(), T::ONE);
            let block = len * inner;
            if block == 0 {
                return Ok(output);
            }
            for (output, input) in output.chunks_mut(block).zip(input.chunks(block)) {
                for start in 0..inner {
                    let positions = || (start..block).step_by(inner);
                    let mut before = W::ONE;
                    for at in positions() {
                        output[at] = round(before);
                        before = before.mul(widen(input[at]));
                    }
                    let mut after = W::ONE;
                    for at in positions().rev() {
                        output[at] = output[at].mul(round(after));
                        after = after.mul(widen(input[at]));
                    }
                }
            }
            Ok(output)
        }
        if let Some(wide) = self.widened()? {
            return wide.products_of_others(len, inner)?.cast(self.dtype());
        }
        let Self::Cpu(input) = self;
        Ok(Self::Cpu(match input {
            CpuData::Float32(input) => {
                CpuData::Float32(products(input, len, inner, f64::from, |x| x as f32)?)
            }
            CpuData::Float64(input) => CpuData::Float64(products(input, len, inner, |x| x, |x| x)?),
            CpuData::Complex64(input) => {
                let round = |z: Complex128| Complex::new(z.re as f32, z.im as f32);
                CpuData::Complex64(products(input, len, inner, Complex64::wide, round)?)
            }
            CpuData::Complex128(input) => {
                CpuData::Complex128(products(input, len, inner, |x| x, |x| x)?)
            }
            _ => return Err(TensorError("products_of_others needs a float dtype".into())),
        }))
    }

    /// `softmax`, or its logarithm, of every group of `len` elements that are `inner` apart.
    pub fn softmax(&self, len: usize, inner: usize, log: bool) -> Result<Self, TensorError> {
        fn compute<T: Arith>(
            input: &[T],
            len: usize,
            inner: usize,
            log: bool,
        ) -> Result<Vec<T>, TensorError> {
            if input.is_empty() {
                return Ok(Vec::new());
            }
            if inner > 1 && len < 16 && len * inner < 64 {
                return in_small_blocks(input, len, inner, log);
            }
            if inner > 1 {
                return along_rows(input, len, inner, log);
            }
            let mut output = reserve_zeroed(input.len())?;
            for_rows(
                (&mut output, len),
                no_output(),
                COSTLY,
                |first, output, _| {
                    let rows = input[first * len..].chunks_exact(len);
                    for (output, input) in output.chunks_exact_mut(len).zip(rows) {
                        let max = extremum(input, true);
                        let exps = output.iter_mut().zip(input);
                        exps.for_each(move |(y, &x)| *y = x.sub(max).exp());
                        let sum = pairwise_sum(output);
                        if log {
                            let sum = sum.ln();
                            let output = output.iter_mut().zip(input);
                            output.for_each(move |(y, &x)| *y = x.sub(max).sub(sum));
                        } else {
                            output.iter_mut().for_each(move |y| *y = y.div(sum));
                        }
                    }
                },
            );
            Ok(output)
        }
        /// The same for small blocks of groups whose elements are `inner` apart. It takes many
        /// blocks at once, so that `exp` can use vector instructions.
        fn in_small_blocks<T: Arith>(
            input: &[T],
            len: usize,
            inner: usize,
            log: bool,
        ) -> Result<Vec<T>, TensorError> {
            const MOST: usize = 1024;
            let block = len * inner;
            let batch = MOST / block * block;
            let mut output = reserve_zeroed(input.len())?;
            let size = (&mut output[..], block);
            for_rows(size, no_output(), COSTLY, |first, output, _| {
                let input = &input[first * block..];
                let mut all_max = [T::ZERO; MOST];
                for (output, input) in output.chunks_mut(batch).zip(input.chunks(batch)) {
                    let blocks = output.chunks_exact_mut(block);
                    let blocks = blocks.zip(input.chunks_exact(block));
                    for ((output, input), max) in blocks.zip(all_max.chunks_exact_mut(inner)) {
                        max.copy_from_slice(&input[..inner]);
                        for row in input[inner..].chunks_exact(inner) {
                            let pairs = max.iter_mut().zip(row);
                            pairs.for_each(|(max, &x)| *max = max.maximum(x));
                        }
                        let rows = output.chunks_exact_mut(inner);
                        for (output, row) in rows.zip(input.chunks_exact(inner)) {
                            let others = row.iter().zip(&*max);
                            let output = output.iter_mut().zip(others);
                            output.for_each(|(y, (&x, &max))| *y = x.sub(max));
                        }
                    }
                    output.iter_mut().for_each(|y| *y = y.exp());
                    let blocks = output.chunks_exact_mut(block);
                    let blocks = blocks.zip(input.chunks_exact(block));
                    for ((output, input), max) in blocks.zip(all_max.chunks_exact(inner)) {
                        let mut sums = [T::ZERO; 64];
                        let sums = &mut sums[..inner];
                        for row in output.chunks_exact(inner) {
                            let pairs = sums.iter_mut().zip(row);
                            pairs.for_each(|(sum, &y)| *sum = sum.add(y));
                        }
                        if log {
                            sums.iter_mut().for_each(|sum| *sum = sum.ln());
                        }
                        let rows = output.chunks_exact_mut(inner);
                        for (output, row) in rows.zip(input.chunks_exact(inner)) {
                            if log {
                                let others = row.iter().zip(max).zip(&*sums);
                                let output = output.iter_mut().zip(others);
                                output.for_each(|(y, ((&x, &max), &sum))| {
                                    *y = x.sub(max).sub(sum);
                                });
                            } else {
                                let output = output.iter_mut().zip(&*sums);
                                output.for_each(|(y, &sum)| *y = y.div(sum));
                            }
                        }
                    }
                }
            });
            Ok(output)
        }
        /// The same for groups whose elements are `inner` apart. It reads whole rows of `inner`
        /// elements, one for each group.
        fn along_rows<T: Arith>(
            input: &[T],
            len: usize,
            inner: usize,
            log: bool,
        ) -> Result<Vec<T>, TensorError> {
            let blocks = input.len() / (len * inner);
            let mut bases = reserve(blocks * inner)?;
            for block in 0..blocks {
                bases.extend((0..inner).map(|column| block * len * inner + column));
            }
            let mut offsets = reserve(len)?;
            offsets.extend((0..len).map(|index| index * inner));
            let size = (input.len(), inner);
            // Subtracting the largest element keeps `exp` from overflowing.
            let max = gather_reduce(input, ReduceOp::Amax, &bases, &offsets)?;
            let mut output = collect_rows(size, no_output(), COSTLY, |first, output, _| {
                let input = input[first * inner..]
                    .chunks_exact(inner)
                    .take(output.len() / inner);
                for (row, input) in (first..).zip(input) {
                    let max = &max[row / len * inner..][..inner];
                    output.extend(input.iter().zip(max).map(|(&x, &max)| x.sub(max).exp()));
                }
            })?;
            let mut sums = gather_reduce(&output, ReduceOp::Sum, &bases, &offsets)?;
            if log {
                sums.iter_mut().for_each(|sum| *sum = sum.ln());
            }
            for_rows(
                (&mut output, inner),
                no_output(),
                CHEAP,
                |first, output, _| {
                    let input = input[first * inner..].chunks_exact(inner);
                    let rows = output.chunks_exact_mut(inner).zip(input);
                    for (row, (output, input)) in (first..).zip(rows) {
                        let group = row / len * inner;
                        let sums = &sums[group..group + inner];
                        if log {
                            let max = &max[group..group + inner];
                            let others = input.iter().zip(max).zip(sums);
                            let output = output.iter_mut().zip(others);
                            output.for_each(|(y, ((&x, &max), &sum))| *y = x.sub(max).sub(sum));
                        } else {
                            let output = output.iter_mut().zip(sums);
                            output.for_each(|(y, &sum)| *y = y.div(sum));
                        }
                    }
                },
            );
            Ok(output)
        }
        if let Some(wide) = self.widened()? {
            return wide.softmax(len, inner, log)?.cast(self.dtype());
        }
        let Self::Cpu(input) = self;
        Ok(Self::Cpu(match input {
            CpuData::Float32(input) => CpuData::Float32(compute(input, len, inner, log)?),
            CpuData::Float64(input) => CpuData::Float64(compute(input, len, inner, log)?),
            _ => return Err(TensorError("softmax needs a float dtype".into())),
        }))
    }

    /// The sums of the products with `other` over runs of `run` elements, one sum for each of `count`
    /// runs that follow each other, and then the first sum again.
    pub fn sum_products(
        &self,
        other: &Self,
        run: usize,
        count: usize,
    ) -> Result<Self, TensorError> {
        fn compute<T: Arith>(
            left: &[T],
            right: &[T],
            run: usize,
            count: usize,
        ) -> Result<Vec<T>, TensorError> {
            let rounds = left.len() / (run * count);
            collect(count, (REDUCED / (rounds * run)).max(1), |range| {
                range.map(|index| {
                    let sums: Vec<T> = (0..rounds)
                        .map(|round| {
                            let part = (round * count + index) * run..;
                            let (left, right) = (&left[part.clone()][..run], &right[part][..run]);
                            pairwise_sum_by(left, right, T::mul)
                        })
                        .collect();
                    pairwise_sum(&sums)
                })
            })
        }
        if let (Some(left), Some(right)) = (self.widened()?, other.widened()?) {
            return left.sum_products(&right, run, count)?.cast(self.dtype());
        }
        same_dtype!(self, other, (left, right) => compute(left, right, run, count)?)
    }

    /// The gradient of `Activation::LeakyRelu` from the gradient of its result, `self`, which can be a
    /// single number for all elements, and its input.
    pub fn leaky_relu_gradient(&self, input: &Self, slope: f64) -> Result<Self, TensorError> {
        fn compute<T: Arith>(g: &[T], x: &[T], slope: T) -> Result<Vec<T>, TensorError> {
            each_of(
                g,
                x,
                CHEAP,
                move |g, x| {
                    if x > T::ZERO { g } else { g.mul(slope) }
                },
            )
        }
        if let (Some(wide), Some(input)) = (self.widened()?, input.widened()?) {
            return wide.leaky_relu_gradient(&input, slope)?.cast(self.dtype());
        }
        same_dtype!(self, input, (g, x) => compute(g, x, rounded(slope))?)
    }

    /// The gradient of a unary operation from the gradient of its result, `self`, and the value
    /// it saved, with PyTorch's formulas. `self` can be a single number for all elements.
    pub fn unary_gradient(&self, saved: &Self, operation: UnaryOp) -> Result<Self, TensorError> {
        fn each<T: Arith>(
            g: &[T],
            s: &[T],
            f: impl Fn(T, T) -> T + Copy + Sync,
        ) -> Result<Vec<T>, TensorError> {
            each_of(g, s, CHEAP, f)
        }
        fn compute<T: Arith>(
            g: &[T],
            s: &[T],
            operation: UnaryOp,
            two_over_sqrt_pi: T,
        ) -> Result<Vec<T>, TensorError> {
            let (zero, one) = (T::ZERO, T::ONE);
            match operation {
                // 0 for NaN, as in PyTorch.
                UnaryOp::Abs => each(g, s, move |g, s| {
                    let sign = if s < zero { one.neg() } else { zero };
                    g.mul(if s > zero { one } else { sign })
                }),
                UnaryOp::Square => each(g, s, move |g, s| g.mul(s.add(s))),
                UnaryOp::Exp => each(g, s, T::mul),
                UnaryOp::Log => each(g, s, T::div),
                UnaryOp::Sqrt => each(g, s, move |g, s| g.div(s.add(s))),
                // Selecting instead of multiplying by 0 keeps an infinite gradient from giving NaN.
                UnaryOp::Relu => each(g, s, move |g, s| if s <= zero { zero } else { g }),
                UnaryOp::Sigmoid => each(g, s, move |g, s| g.mul(one.sub(s)).mul(s)),
                UnaryOp::Tanh => each(g, s, move |g, s| g.mul(one.sub(s.mul(s)))),
                UnaryOp::Erf => each_of(g, s, COSTLY, move |g, s| {
                    s.mul(s).neg().exp().mul(two_over_sqrt_pi).mul(g)
                }),
                UnaryOp::Sin => each(g, &unary_values(s, UnaryOp::Cos)?, T::mul),
                UnaryOp::Cos => each(g, &unary_values(s, UnaryOp::Sin)?, move |g, sin| {
                    g.mul(sin.neg())
                }),
                UnaryOp::Tan => each_of(g, s, COSTLY, move |g, s| {
                    let tan = s.precisely(f64::tan);
                    g.mul(one.add(tan.mul(tan)))
                }),
                UnaryOp::Atan => each(g, s, move |g, s| g.div(one.add(s.mul(s)))),
                UnaryOp::Log1p => each(g, s, move |g, s| g.div(one.add(s))),
                UnaryOp::Expm1 => each_of(g, s, COSTLY, move |g, s| g.mul(s.exp())),
                UnaryOp::Log2 => each(g, s, move |g, s| {
                    g.div(s.precisely(|x| x * std::f64::consts::LN_2))
                }),
                UnaryOp::Log10 => each(g, s, move |g, s| {
                    g.div(s.precisely(|x| x * std::f64::consts::LN_10))
                }),
                UnaryOp::Floor | UnaryOp::Ceil | UnaryOp::Round => each(g, s, move |_, _| zero),
                UnaryOp::Neg | UnaryOp::BitNot | UnaryOp::Conj | UnaryOp::Sgn => Err(TensorError(
                    "internal error: this operation saves no value".into(),
                )),
            }
        }
        if let (Some(wide), Some(saved)) = (self.widened()?, saved.widened()?) {
            return wide.unary_gradient(&saved, operation)?.cast(self.dtype());
        }
        let (Self::Cpu(gradient), Self::Cpu(saved)) = (self, saved);
        Ok(Self::Cpu(match (gradient, saved) {
            (CpuData::Float32(g), CpuData::Float32(s)) => {
                CpuData::Float32(compute(g, s, operation, std::f32::consts::FRAC_2_SQRT_PI)?)
            }
            (CpuData::Float64(g), CpuData::Float64(s)) => {
                CpuData::Float64(compute(g, s, operation, std::f64::consts::FRAC_2_SQRT_PI)?)
            }
            _ => return Err(TensorError("gradients must share a float dtype".into())),
        }))
    }

    /// An activation of each element in one pass, and its slope there if `with_slope`.
    pub fn activation(
        &self,
        activation: Activation,
        with_slope: bool,
    ) -> Result<(Self, Option<Self>), TensorError> {
        fn both<T: Arith>(
            input: &[T],
            grain: usize,
            function: impl Fn(T) -> (T, T) + Sync,
        ) -> Result<(Vec<T>, Vec<T>), TensorError> {
            let len = input.len();
            let (mut output, mut slopes) = (reserve(len)?, reserve(len)?);
            for_rows(
                (&mut output.spare_capacity_mut()[..len], 1),
                (&mut slopes.spare_capacity_mut()[..len], 1),
                grain,
                |first, output, slopes| {
                    let pairs = output.iter_mut().zip(slopes);
                    for ((output, slope), &x) in pairs.zip(&input[first..]) {
                        let (y, dy) = function(x);
                        output.write(y);
                        slope.write(dy);
                    }
                },
            );
            // SAFETY: there is room for `len` elements in both. `for_rows` has passed on each of
            // them, and `input` is as long, so that all were written.
            unsafe {
                output.set_len(len);
                slopes.set_len(len);
            }
            Ok((output, slopes))
        }
        fn compute<T: Arith>(
            input: &[T],
            activation: Activation,
            with_slope: bool,
        ) -> Result<(Vec<T>, Option<Vec<T>>), TensorError> {
            use std::f64::consts::{FRAC_1_SQRT_2, FRAC_2_SQRT_PI};
            let [one, half] = [1.0, 0.5].map(rounded::<T>);
            let approximate = match activation {
                Activation::Gelu { approximate } => approximate,
                Activation::Cube => {
                    let three = rounded::<T>(3.0);
                    let value = |x: T| x.mul(x).mul(x);
                    if !with_slope {
                        return Ok((convert(input, CHEAP, value)?, None));
                    }
                    let slope = move |x: T| x.mul(x).mul(three);
                    let (output, slopes) = both(input, CHEAP, |x| (value(x), slope(x)))?;
                    return Ok((output, Some(slopes)));
                }
                Activation::LeakyRelu(slope) => {
                    let slope = rounded::<T>(slope);
                    let slope = move |x: T| if x > T::ZERO { one } else { slope };
                    let value = move |x: T| x.mul(slope(x));
                    // `leaky_relu_gradient` finds the slopes again, which is faster than storing them.
                    return Ok((convert(input, CHEAP, value)?, None));
                }
                Activation::HardSwish => {
                    let [zero, three, six] = [0.0, 3.0, 6.0].map(rounded::<T>);
                    let below = three.neg();
                    let value = move |x: T| {
                        // Between 0 and 6, and NaN for NaN.
                        let factor = x.add(three);
                        let factor = if factor < zero { zero } else { factor };
                        let factor = if factor > six { six } else { factor };
                        x.mul(factor).div(six)
                    };
                    if !with_slope {
                        return Ok((convert(input, CHEAP, value)?, None));
                    }
                    let (output, slopes) = both(input, CHEAP, |x| {
                        let bent = x.add(x).add(three).div(six);
                        let slope = if x <= below { zero } else { bent };
                        (value(x), if x >= three { one } else { slope })
                    })?;
                    return Ok((output, Some(slopes)));
                }
            };
            if approximate {
                let [cubic, scale] = [0.044715, FRAC_2_SQRT_PI * FRAC_1_SQRT_2].map(rounded::<T>);
                let steeper = rounded::<T>(3.0 * 0.044715);
                let share = move |x: T| x.add(x.mul(x).mul(x).mul(cubic)).mul(scale).tanh();
                let value = move |x: T, tanh: T| x.mul(tanh.add(one).mul(half));
                if !with_slope {
                    return Ok((convert(input, COSTLY, |x| value(x, share(x)))?, None));
                }
                let (output, slopes) = both(input, COSTLY, |x| {
                    let tanh = share(x);
                    let inner = one.add(x.mul(x).mul(steeper)).mul(scale);
                    let change = one.sub(tanh.mul(tanh)).mul(inner).mul(half);
                    (value(x, tanh), tanh.add(one).mul(half).add(x.mul(change)))
                })?;
                return Ok((output, Some(slopes)));
            }
            let density = rounded::<T>(FRAC_2_SQRT_PI * FRAC_1_SQRT_2 * 0.5);
            if !with_slope {
                return Ok((convert(input, COSTLY, |x| x.mul(x.normal()))?, None));
            }
            let (output, slopes) = both(input, COSTLY, |x| {
                let below = x.normal();
                let density = x.mul(x).mul(half).neg().exp_below_one().mul(density);
                (x.mul(below), below.add(x.mul(density)))
            })?;
            Ok((output, Some(slopes)))
        }
        if let Some(wide) = self.widened()? {
            let (output, slopes) = wide.activation(activation, with_slope)?;
            let slopes = slopes.map(|slopes| slopes.cast(self.dtype()));
            return Ok((output.cast(self.dtype())?, slopes.transpose()?));
        }
        let Self::Cpu(input) = self;
        let (output, slopes) = match input {
            CpuData::Float32(input) => {
                let (output, slopes) = compute(input, activation, with_slope)?;
                (CpuData::Float32(output), slopes.map(CpuData::Float32))
            }
            CpuData::Float64(input) => {
                let (output, slopes) = compute(input, activation, with_slope)?;
                (CpuData::Float64(output), slopes.map(CpuData::Float64))
            }
            _ => return Err(TensorError("an activation needs a float dtype".into())),
        };
        Ok((Self::Cpu(output), slopes.map(Self::Cpu)))
    }

    /// Change the elements in place for a step of an optimizer. `first` and `second` have the
    /// same length and dtype.
    pub fn change(
        &mut self,
        first: &Self,
        second: &Self,
        change: Change,
    ) -> Result<(), TensorError> {
        fn each<T: Arith>(
            values: &mut [T],
            (first, second): (&[T], &[T]),
            grain: usize,
            new: impl Fn(T, T, T) -> T + Copy + Sync,
        ) {
            for_rows((values, 1), no_output(), grain, |start, values, _| {
                let others = first[start..].iter().zip(&second[start..]);
                let values = values.iter_mut().zip(others);
                values.for_each(move |(x, (&a, &b))| *x = new(*x, a, b));
            });
        }
        fn compute<T: Arith>(x: &mut [T], others: (&[T], &[T]), change: Change, t: fn(f64) -> T) {
            match change {
                Change::Towards(weight) if weight < 0.5 => {
                    let weight = t(weight);
                    let new = move |x: T, end: T, _| x.add(end.sub(x).mul(weight));
                    each(x, others, CHEAP, new);
                }
                Change::Towards(weight) => {
                    let rest = t(1.0 - weight);
                    let new = move |x: T, end: T, _| end.sub(end.sub(x).mul(rest));
                    each(x, others, CHEAP, new);
                }
                Change::Scaled { keep, rate } => {
                    let [keep, rate] = [keep, rate].map(t);
                    let new = move |x: T, a: T, _| x.mul(keep).add(a.mul(rate));
                    each(x, others, CHEAP, new);
                }
                Change::AverageSquare(beta) => {
                    let (beta, rest) = (t(beta), t(1.0 - beta));
                    let new = move |x: T, g: T, _| x.mul(beta).add(g.mul(rest).mul(g));
                    each(x, others, CHEAP, new);
                }
                Change::AdamStep {
                    keep,
                    rate,
                    correction,
                    eps,
                } => {
                    let [keep, rate, correction, eps] = [keep, rate, correction, eps].map(t);
                    each(x, others, COSTLY, move |x, average, square| {
                        let scale = square.sqrt().div(correction).add(eps);
                        x.mul(keep).sub(average.mul(rate).div(scale))
                    });
                }
            }
        }
        if [first, second]
            .iter()
            .any(|other| other.len() != self.len())
        {
            return Err(TensorError("internal error: lengths differ".into()));
        }
        if let (Some(mut wide), Some(first), Some(second)) =
            (self.widened()?, first.widened()?, second.widened()?)
        {
            wide.change(&first, &second, change)?;
            *self = wide.cast(self.dtype())?;
            return Ok(());
        }
        let (Self::Cpu(values), Self::Cpu(first), Self::Cpu(second)) = (self, first, second);
        match (values, first, second) {
            (CpuData::Float32(x), CpuData::Float32(a), CpuData::Float32(b)) => {
                compute(x, (a, b), change, |number| number as f32);
            }
            (CpuData::Float64(x), CpuData::Float64(a), CpuData::Float64(b)) => {
                compute(x, (a, b), change, |number| number);
            }
            _ => return Err(TensorError("optimizers need one float dtype".into())),
        }
        Ok(())
    }

    /// The gradient of `softmax` or `log_softmax` over rows of `len` elements from the gradient
    /// of its `result`, `self`.
    pub fn softmax_gradient(
        &self,
        result: &Self,
        len: usize,
        log: bool,
    ) -> Result<Self, TensorError> {
        fn compute<T: Arith>(
            gradient: &[T],
            result: &[T],
            len: usize,
            log: bool,
        ) -> Result<Vec<T>, TensorError> {
            let size = (gradient.len(), len);
            collect_rows(size, no_output(), COSTLY, |first, output, _| {
                let range = first * len..first * len + output.len();
                let rows = gradient[range.clone()].chunks_exact(len);
                for (gradient, result) in rows.zip(result[range].chunks_exact(len)) {
                    let pairs = gradient.iter().zip(result);
                    if log {
                        let sum = pairwise_sum(gradient);
                        output.extend(pairs.map(move |(&g, &y)| g.sub(y.exp().mul(sum))));
                    } else {
                        let sum = pairwise_sum_by(gradient, result, T::mul);
                        output.extend(pairs.map(move |(&g, &y)| g.sub(sum).mul(y)));
                    }
                }
            })
        }
        if let (Some(wide), Some(result)) = (self.widened()?, result.widened()?) {
            return wide.softmax_gradient(&result, len, log)?.cast(self.dtype());
        }
        same_dtype!(self, result, (gradient, result) => compute(gradient, result, len, log)?)
    }

    /// The average of each region of each image.
    pub fn average_regions(&self, regions: &Regions) -> Result<Self, TensorError> {
        fn compute<T: Arith>(input: &[T], regions: &Regions) -> Result<Vec<T>, TensorError> {
            let Regions { rows, columns, .. } = regions;
            let (image, width) = (regions.image[0] * regions.image[1], regions.image[1]);
            let size = rows.len() * columns.len();
            let mut output = reserve_zeroed(input.len() / image * size)?;
            let grain = (CHEAP * size / image).max(1);
            let covers = |regions: &[Region], len: usize| matches!(regions, [region] if region.to - region.from == len && region.size == len);
            let whole = covers(rows, image / width) && covers(columns, width);
            for_rows(
                (&mut output, size),
                no_output(),
                grain,
                |first, output, _| {
                    let images = input[first * image..].chunks_exact(image);
                    for (output, image) in output.chunks_exact_mut(size).zip(images) {
                        if whole {
                            output[0] = pairwise_sum(image).div_len(image.len());
                            continue;
                        }
                        for (output, row) in output.chunks_exact_mut(columns.len()).zip(rows) {
                            // Adding whole rows reads the memory in order.
                            for line in image.chunks_exact(width).take(row.to).skip(row.from) {
                                for (sum, column) in output.iter_mut().zip(columns) {
                                    *sum = Arith::add(*sum, sum_of(&line[column.from..column.to]));
                                }
                            }
                            for (sum, column) in output.iter_mut().zip(columns) {
                                *sum = sum.div_len(row.size * column.size);
                            }
                        }
                    }
                },
            );
            Ok(output)
        }
        /// `pairwise_sum`, which is slower for the few numbers of the usual windows.
        fn sum_of<T: Arith>(values: &[T]) -> T {
            match values {
                [a, b] => a.add(*b),
                [a, b, c] => a.add(*b).add(*c),
                _ => pairwise_sum(values),
            }
        }
        Ok(calculate!(self, input => compute(input, regions)?))
    }

    /// The gradient of the input of `average_regions` from the gradient of its result, `self`.
    pub fn average_regions_gradient(&self, regions: &Regions) -> Result<Self, TensorError> {
        fn compute<T: Arith>(gradient: &[T], regions: &Regions) -> Result<Vec<T>, TensorError> {
            let Regions { rows, columns, .. } = regions;
            let (image, width) = (regions.image[0] * regions.image[1], regions.image[1]);
            let size = rows.len() * columns.len();
            let mut output = reserve_zeroed(gradient.len() / size * image)?;
            for_rows(
                (&mut output, image),
                no_output(),
                CHEAP,
                |first, output, _| {
                    let gradients = gradient[first * size..].chunks_exact(size);
                    for (image, gradient) in output.chunks_exact_mut(image).zip(gradients) {
                        for (gradient, row) in gradient.chunks_exact(columns.len()).zip(rows) {
                            let lines = image.chunks_exact_mut(width).take(row.to).skip(row.from);
                            for line in lines {
                                for (gradient, column) in gradient.iter().zip(columns) {
                                    let share = gradient.div_len(row.size * column.size);
                                    let line = line[column.from..column.to].iter_mut();
                                    line.for_each(|sum| *sum = Arith::add(*sum, share));
                                }
                            }
                        }
                    }
                },
            );
            Ok(output)
        }
        Ok(calculate!(self, gradient => compute(gradient, regions)?))
    }

    /// Scale each row of `len` elements to mean 0 and variance 1, adding `eps` to the variance.
    /// Also returns what each row was multiplied by, its mean in two parts, where the second is what
    /// rounding took from the first, and its variance.
    ///
    /// With `affine`, the output is then multiplied by its first storage and the second is added:
    /// one number of each for every `run` elements, and from the first again after the last one.
    pub fn normalize_rows(
        &self,
        len: usize,
        eps: f64,
        affine: Option<([&Self; 2], usize)>,
    ) -> Result<(Self, [Self; 4]), TensorError> {
        fn compute<T: Arith>(
            input: &[T],
            len: usize,
            eps: T,
            affine: Option<([&[T]; 2], usize)>,
        ) -> Result<(Vec<T>, [Vec<T>; 4]), TensorError> {
            // The four numbers of each row.
            let mut all = reserve_zeroed(input.len() / len * 4)?;
            let (size, second) = ((input.len(), len), (&mut all[..], 4));
            let output = collect_rows(size, second, COSTLY, |first, output, all| {
                let rows = input[first * len..].chunks_exact(len);
                for ((row, to), index) in rows.zip(all.as_chunks_mut::<4>().0).zip(first..) {
                    let mean = pairwise_sum(row).div_len(len);
                    // Twice, because the first mean is rounded: equal numbers must become exactly 0.
                    let [rest, squares] = moments(row, mean).map(|sum| sum.div_len(len));
                    let moved = move |x: T| x.sub(mean).sub(rest);
                    // `rest` is tiny, but for large equal numbers rounding could go below 0.
                    let variance = squares.sub(rest.mul(rest));
                    let variance = if variance < T::ZERO {
                        T::ZERO
                    } else {
                        variance
                    };
                    let scale = T::ONE.div(variance.add(eps).sqrt());
                    let scaled = move |x: T| moved(x).mul(scale);
                    match affine {
                        None => drop(output.extend(row.iter().map(move |&x| scaled(x)))),
                        Some(([weight, bias], 1)) if weight.len() == len => {
                            let row = row.iter().zip(weight).zip(bias);
                            output.extend(row.map(move |((&x, &w), &b)| scaled(x).mul(w).add(b)));
                        }
                        Some(([weight, bias], run)) => {
                            for (row, place) in row.chunks_exact(run).zip(index * (len / run)..) {
                                let place = place % weight.len();
                                let (w, b) = (weight[place], bias[place]);
                                output.extend(row.iter().map(move |&x| scaled(x).mul(w).add(b)));
                            }
                        }
                    }
                    *to = [scale, mean, rest, variance];
                }
            })?;
            let column = |index: usize| all.iter().skip(index).step_by(4).copied().collect();
            Ok((output, [0, 1, 2, 3].map(column)))
        }
        if let Some(wide) = self.widened()? {
            let affine = match affine {
                Some(([weight, bias], run)) => {
                    let dtype = wide.dtype();
                    Some(([weight.cast(dtype)?, bias.cast(dtype)?], run))
                }
                None => None,
            };
            let affine = affine.as_ref().map(|(parts, run)| (parts.each_ref(), *run));
            let (output, [scales, means, rests, variances]) =
                wide.normalize_rows(len, eps, affine)?;
            let narrow = |storage: Self| storage.cast(self.dtype());
            let all = [
                narrow(scales)?,
                narrow(means)?,
                narrow(rests)?,
                narrow(variances)?,
            ];
            return Ok((narrow(output)?, all));
        }
        let Self::Cpu(input) = self;
        macro_rules! affine {
            ($type:ty) => {{
                let values = Self::cpu_values::<$type>;
                match affine {
                    Some(([weight, bias], run)) => match (values(weight), values(bias)) {
                        (Some(weight), Some(bias)) => Some(([weight, bias], run)),
                        _ => {
                            return Err(TensorError(
                                "layer_norm parameters must share a dtype".into(),
                            ));
                        }
                    },
                    None => None,
                }
            }};
        }
        let (output, all) = match input {
            _ if len == 0 || self.len() == 0 => {
                (input.clone(), std::array::from_fn(|_| input.clone()))
            }
            CpuData::Float32(input) => {
                let (output, all) = compute(input, len, eps as f32, affine!(f32))?;
                (CpuData::Float32(output), all.map(CpuData::Float32))
            }
            CpuData::Float64(input) => {
                let (output, all) = compute(input, len, eps, affine!(f64))?;
                (CpuData::Float64(output), all.map(CpuData::Float64))
            }
            _ => return Err(TensorError("layer_norm needs a float dtype".into())),
        };
        Ok((Self::Cpu(output), all.map(Self::Cpu)))
    }

    /// The gradient of the input of `normalize_rows` from the gradient of its output, `self`.
    pub fn normalize_rows_gradient(
        &self,
        output: &Self,
        scales: &Self,
        len: usize,
    ) -> Result<Self, TensorError> {
        fn compute<T: Arith>(
            gradient: &[T],
            output: &[T],
            scales: &[T],
            len: usize,
        ) -> Result<Vec<T>, TensorError> {
            let size = (gradient.len(), len);
            collect_rows(size, no_output(), COSTLY, |first, result, _| {
                let range = first * len..first * len + result.len();
                let rows = gradient[range.clone()].chunks_exact(len);
                let rows = rows.zip(output[range].chunks_exact(len));
                for ((gradient, output), &scale) in rows.zip(&scales[first..]) {
                    // Moving or stretching a whole row changes nothing, so remove those parts.
                    let mean = pairwise_sum(gradient).div_len(len);
                    let stretch = pairwise_sum_by(gradient, output, T::mul).div_len(len);
                    let pairs = gradient.iter().zip(output);
                    result.extend(
                        pairs.map(move |(&g, &y)| g.sub(mean).sub(y.mul(stretch)).mul(scale)),
                    );
                }
            })
        }
        if let (Some(wide), Some(output), Some(scales)) =
            (self.widened()?, output.widened()?, scales.widened()?)
        {
            let result = wide.normalize_rows_gradient(&output, &scales, len)?;
            return result.cast(self.dtype());
        }
        let (Self::Cpu(gradient), Self::Cpu(output), Self::Cpu(scales)) = (self, output, scales);
        Ok(Self::Cpu(match (gradient, output, scales) {
            _ if len == 0 || self.len() == 0 => gradient.clone(),
            (CpuData::Float32(g), CpuData::Float32(y), CpuData::Float32(s)) => {
                CpuData::Float32(compute(g, y, s, len)?)
            }
            (CpuData::Float64(g), CpuData::Float64(y), CpuData::Float64(s)) => {
                CpuData::Float64(compute(g, y, s, len)?)
            }
            _ => {
                return Err(TensorError(
                    "layer_norm gradients must share a dtype".into(),
                ));
            }
        }))
    }

    /// The given `rows` of `width` elements, of a matrix that begins at `start`.
    pub fn take_rows(
        &self,
        start: usize,
        strides: [usize; 2],
        rows: &[usize],
        width: usize,
    ) -> Result<Self, TensorError> {
        Ok(keep_dtype!(self, input => {
            // An empty matrix may begin past the end of its storage; then nothing is read.
            let size = (rows.len() * width, width);
            collect_rows(size, no_output(), CHEAP, |first, output, _| {
                let count = output.len() / width;
                for &row in &rows[first..first + count] {
                    let start = start + row * strides[0];
                    if strides[1] == 1 {
                        output.extend(input[start..start + width].iter().copied());
                    } else {
                        output.extend((0..width).map(|column| input[start + column * strides[1]]));
                    }
                }
            })?
        }))
    }

    /// The reverse of `take_rows`: add the rows of `self` to `len` zeros.
    pub fn add_rows(&self, rows: &[usize], width: usize, len: usize) -> Result<Self, TensorError> {
        Ok(calculate!(self, values => {
            let mut output = reserve_zeroed(len)?;
            add_each_row(&mut output, values, rows, width);
            output
        }))
    }

    /// The product of the sparse matrix with these values and a dense one of the same dtype, which
    /// has `width` numbers for each column of the sparse one.
    #[cfg(feature = "python")]
    pub fn sparse_matmul(
        &self,
        rows: &SparseRows,
        dense: &Self,
        width: usize,
    ) -> Result<Self, TensorError> {
        let wide = dense.widened()?;
        let Self::Cpu(dense) = wide.as_ref().unwrap_or(dense);
        fn same<T: Element>(data: &CpuData) -> Result<&[T], TensorError> {
            T::view(data).ok_or_else(not_wide)
        }
        Ok(calculate!(self, values => sparse_products(rows, values, same(dense)?, width)?))
    }

    /// `add_rows` to this storage, which must have the wide dtype of `values`.
    pub fn add_to_rows(
        &mut self,
        values: &Self,
        rows: &[usize],
        width: usize,
    ) -> Result<(), TensorError> {
        let (Self::Cpu(output), Self::Cpu(values)) = (self, values);
        match (output, values) {
            (CpuData::Bool(output), CpuData::Bool(values)) => {
                add_each_row(output, values, rows, width);
            }
            (CpuData::Int64(output), CpuData::Int64(values)) => {
                add_each_row(output, values, rows, width);
            }
            (CpuData::Float32(output), CpuData::Float32(values)) => {
                add_each_row(output, values, rows, width);
            }
            (CpuData::Float64(output), CpuData::Float64(values)) => {
                add_each_row(output, values, rows, width);
            }
            (CpuData::Complex64(output), CpuData::Complex64(values)) => {
                add_each_row(output, values, rows, width);
            }
            (CpuData::Complex128(output), CpuData::Complex128(values)) => {
                add_each_row(output, values, rows, width);
            }
            _ => return Err(not_wide()),
        }
        Ok(())
    }

    /// For groups of `len` elements that are `inner` apart, the position of the largest (or
    /// smallest) one in its group: the first of equal ones, and the first NaN before all others.
    /// No size may be 0.
    pub fn arg_extremum(
        &self,
        len: usize,
        inner: usize,
        largest: bool,
    ) -> Result<Vec<i64>, TensorError> {
        fn compute<T: Element>(
            input: &[T],
            (len, inner): (usize, usize),
            better: impl Fn(T, T) -> bool + Sync,
        ) -> Result<Vec<i64>, TensorError> {
            let grain = (COSTLY / len).max(1);
            collect(input.len() / len, grain, |range| {
                range.map(|index| {
                    let group = &input[index / inner * len * inner + index % inner..];
                    let mut best = 0;
                    for position in 1..len {
                        if better(group[position * inner], group[best * inner]) {
                            best = position;
                        }
                    }
                    best as i64
                })
            })
        }
        if let Some(wide) = self.widened()? {
            return wide.arg_extremum(len, inner, largest);
        }
        let sizes = (len, inner);
        let Self::Cpu(input) = self;
        match (input, largest) {
            (CpuData::Int64(input), true) => compute(input, sizes, |a, b| a > b),
            (CpuData::Int64(input), false) => compute(input, sizes, |a, b| a < b),
            (CpuData::Float32(input), true) => {
                compute(input, sizes, |a, b| a > b || (a.is_nan() && !b.is_nan()))
            }
            (CpuData::Float32(input), false) => {
                compute(input, sizes, |a, b| a < b || (a.is_nan() && !b.is_nan()))
            }
            (CpuData::Float64(input), true) => {
                compute(input, sizes, |a, b| a > b || (a.is_nan() && !b.is_nan()))
            }
            (CpuData::Float64(input), false) => {
                compute(input, sizes, |a, b| a < b || (a.is_nan() && !b.is_nan()))
            }
            _ => Err(TensorError(format!(
                "argmax does not support {}",
                self.dtype().name()
            ))),
        }
    }

    /// Reduce, for each output base offset, the elements at `base + offset`.
    pub fn reduce_gathered(
        &self,
        operation: ReduceOp,
        bases: &[usize],
        offsets: &[usize],
    ) -> Result<Self, TensorError> {
        Ok(calculate!(self, input => gather_reduce(input, operation, bases, offsets)?))
    }

    /// Multiply row-major `m x k` and `k x n` matrices of the same dtype, one pair for each of
    /// the `starts`. No size may be 0.
    pub fn matmul(
        &self,
        other: &Self,
        sizes: (usize, usize, usize),
        starts: &[(usize, usize)],
        flipped: [bool; 2],
    ) -> Result<Self, TensorError> {
        if let (Some(left), Some(right)) = (self.widened()?, other.widened()?) {
            let product = left.matmul(&right, sizes, starts, flipped)?;
            return product.cast(self.dtype());
        }
        let (m, k, n) = sizes;
        // Sums over whole rows of both matrices. Accelerate is only slow for a single one.
        let is_float = matches!(self.dtype(), DType::Float32 | DType::Float64);
        #[cfg(target_os = "macos")]
        if let (1, [starts]) = (m * n, starts)
            && let Some(result) = accelerate::dot(self, other, k, *starts)
        {
            return Ok(result);
        }
        if is_float && (cfg!(not(target_os = "macos")) || m * n == 1) {
            if n == 1 && !flipped[0] {
                let starts = starts.iter().copied();
                return same_dtype!(self, other, (left, right) => dots(left, right, (m, k), starts)?);
            }
            if m == 1 && flipped[1] {
                let starts = starts.iter().map(|&(left, right)| (right, left));
                return same_dtype!(self, other, (left, right) => dots(right, left, (n, k), starts)?);
            }
        }
        if is_float && cfg!(not(target_os = "macos")) {
            if k == 1 && n >= 8 {
                return same_dtype!(self, other, (left, right) => outer(left, right, (m, n), starts)?);
            }
            if few_columns(n, k) && m > n && !flipped[0] {
                return same_dtype!(self, other, (left, right) => {
                    column_products(left, right, sizes, starts, flipped[1])?
                });
            }
        }
        #[cfg(target_os = "macos")]
        if let Some(result) = accelerate::matmul(self, other, sizes, starts, flipped)? {
            return Ok(result);
        }
        if reads_flipped(self.dtype(), sizes) {
            return same_dtype!(self, other, (left, right) => {
                library_products(left, right, sizes, starts, flipped)?
            });
        }
        if flipped != [false; 2] {
            return Err(TensorError(
                "internal error: this product cannot be flipped".into(),
            ));
        }
        same_dtype!(self, other, (left, right) => matmul_values(left, right, sizes, starts)?)
    }

    /// The sum of the products of `count` row-major `m x k` matrices and `n x k` matrices that are
    /// read as `k x n`, without memory for each product. None if there is no library for this.
    pub fn matmul_sum(
        &self,
        other: &Self,
        (m, k, n): (usize, usize, usize),
        count: usize,
    ) -> Result<Option<Self>, TensorError> {
        fn compute<T: Arith>(
            left: &[T],
            right: &[T],
            (m, k, n): (usize, usize, usize),
            count: usize,
        ) -> Result<Vec<T>, TensorError> {
            let mut output = reserve_zeroed(m * n)?;
            if cfg!(target_os = "macos") {
                for index in 0..count {
                    let left = &left[index * m * k..(index + 1) * m * k];
                    let right = &right[index * n * k..(index + 1) * n * k];
                    T::library_product(&mut output, left, right, (m, k, n), [false, true])?;
                }
                return Ok(output);
            }
            // Each thread adds up some rows of the sum, or of the flipped sum if it has more.
            let flip = n > m;
            let (left, right, m, n) = if flip {
                (right, left, n, m)
            } else {
                (left, right, m, n)
            };
            let rows = m.div_ceil(2 * get_num_threads());
            for_matrices(
                (&mut output, rows * n),
                no_output(),
                (PRODUCTS / k / count.max(1)).max(1),
                |part, output, _| {
                    let sizes = (output.len() / n, k, n);
                    (0..count).try_for_each(|index| {
                        let left = &left[(index * m + part * rows) * k..][..sizes.0 * k];
                        let right = &right[index * n * k..(index + 1) * n * k];
                        T::library_product(output, left, right, sizes, [false, true]).map(drop)
                    })
                },
            )?;
            if flip {
                output = by_rows(&output, n)?;
            }
            Ok(output)
        }
        let sizes = (m, k, n);
        if !reads_flipped(self.dtype(), sizes) {
            return Ok(None);
        }
        Ok(match (self, other) {
            (Self::Cpu(CpuData::Float32(left)), Self::Cpu(CpuData::Float32(right))) => {
                Some(CpuData::Float32(compute(left, right, sizes, count)?))
            }
            (Self::Cpu(CpuData::Float64(left)), Self::Cpu(CpuData::Float64(right))) => {
                Some(CpuData::Float64(compute(left, right, sizes, count)?))
            }
            _ => None,
        }
        .map(Self::Cpu))
    }

    /// Rows of `columns` elements that are 0 outside of the range `keep(row)`.
    pub fn keep_columns(
        &self,
        columns: usize,
        keep: impl Fn(usize) -> Range<usize> + Sync,
    ) -> Result<Self, TensorError> {
        fn copy<T: Element>(
            input: &[T],
            zero: T,
            columns: usize,
            keep: impl Fn(usize) -> Range<usize> + Sync,
        ) -> Result<Vec<T>, TensorError> {
            let size = (input.len(), columns);
            collect_rows(size, no_output(), CHEAP, |first, output, _| {
                let rows = input[first * columns..].chunks_exact(columns);
                for (row, input) in (first..).zip(rows).take(output.len() / columns) {
                    let Range { start, end } = keep(row);
                    output.extend(repeat_n(zero, start));
                    output.extend(input[start..end].iter().copied());
                    output.extend(repeat_n(zero, columns - end));
                }
            })
        }
        Ok(keep_dtype!(self, input => copy(input, Default::default(), columns, keep)?))
    }

    /// `clamp` between two numbers, storages of one element with the dtype of `self`.
    pub fn clamp(&self, min: &Self, max: &Self) -> Result<Self, TensorError> {
        fn each<T: Arith>(input: &[T], [min, max]: [&Storage; 2]) -> Result<Vec<T>, TensorError> {
            let bounds = (min.cpu_values::<T>(), max.cpu_values::<T>());
            let (Some(&[min]), Some(&[max])) = bounds else {
                return Err(TensorError("internal error: wrong bounds for clamp".into()));
            };
            convert(input, CHEAP, move |x| at_most(at_least(x, min), max))
        }
        if let (Some(wide), Some(min), Some(max)) =
            (self.widened()?, min.widened()?, max.widened()?)
        {
            return wide.clamp(&min, &max)?.cast(self.dtype());
        }
        Ok(calculate!(self, input => each(input, [min, max])?))
    }

    pub fn binary_contiguous(
        &self,
        other: &Self,
        operation: BinaryOp,
    ) -> Result<Self, TensorError> {
        same_dtype!(self, other, (left, right) => contiguous_values(left, right, operation)?)
    }

    /// `torch.where`: `self` where true, else `other`; `strides` broadcast the condition,
    /// `self` and `other` to `shape`.
    pub fn where_select(
        &self,
        other: &Self,
        condition: &Self,
        shape: &[usize],
        strides: [Vec<usize>; 3],
    ) -> Result<Self, TensorError> {
        let condition = condition
            .cpu_values::<bool>()
            .ok_or_else(|| TensorError("where condition must be bool".into()))?;
        let (Self::Cpu(input), Self::Cpu(other)) = (self, other);
        Ok(Self::Cpu(same_values!(
            (input, other), (input, other) => {
                Element::wrap(where_values(condition, input, other, shape, &strides)?)
            },
            "Binary operands must share a dtype"
        )))
    }

    /// Compare two same-dtype storages elementwise into bool storage.
    pub fn compare(
        &self,
        other: &Self,
        comparison: Comparison,
        layout: Option<BroadcastLayout<'_>>,
    ) -> Result<Self, TensorError> {
        let compare = |left: &CpuData, right: &CpuData| -> Result<Vec<bool>, TensorError> {
            match (left, right) {
                (CpuData::Bool(l), CpuData::Bool(r)) => {
                    compare_values(l, r, comparison, layout.as_ref())
                }
                (CpuData::Int64(l), CpuData::Int64(r)) => {
                    compare_values(l, r, comparison, layout.as_ref())
                }
                (CpuData::Float32(l), CpuData::Float32(r)) => {
                    compare_values(l, r, comparison, layout.as_ref())
                }
                (CpuData::Float64(l), CpuData::Float64(r)) => {
                    compare_values(l, r, comparison, layout.as_ref())
                }
                (CpuData::Complex64(l), CpuData::Complex64(r)) => {
                    compare_values(l, r, comparison, layout.as_ref())
                }
                (CpuData::Complex128(l), CpuData::Complex128(r)) => {
                    compare_values(l, r, comparison, layout.as_ref())
                }
                _ => Err(TensorError("Binary operands must share a dtype".into())),
            }
        };
        match (self, other) {
            (Self::Cpu(left), Self::Cpu(right)) => {
                Ok(Self::Cpu(CpuData::Bool(compare(left, right)?)))
            }
        }
    }

    pub fn binary_broadcast(
        &self,
        other: &Self,
        operation: BinaryOp,
        layout: BroadcastLayout<'_>,
    ) -> Result<Self, TensorError> {
        same_dtype!(self, other, (left, right) => broadcast_values(left, right, operation, &layout)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runs_visit_every_element_in_order() {
        type Case<'a> = (&'a [usize], [&'a [usize]; 2], usize);
        // (shape, strides of two operands, expected number of runs)
        let cases: [Case<'_>; 8] = [
            (&[], [&[], &[]], 1),
            (&[2, 3, 4], [&[12, 4, 1], &[12, 4, 1]], 1),
            (&[2, 3, 4], [&[12, 4, 1], &[0, 0, 0]], 1),
            (&[2, 3, 4], [&[12, 4, 1], &[0, 4, 1]], 2),
            (&[2, 3, 4], [&[12, 4, 1], &[3, 1, 0]], 6),
            (&[2, 3, 4], [&[4, 0, 1], &[0, 1, 0]], 6),
            (&[3, 1, 4], [&[1, 0, 0], &[0, 0, 1]], 3),
            (&[2, 0, 4], [&[4, 4, 1], &[0, 0, 0]], 0),
        ];
        for (shape, strides, expected_runs) in cases {
            let mut expected = Vec::new();
            for flat in 0..shape.iter().product() {
                let (mut rest, mut offsets) = (flat, [0; 2]);
                for (axis, &size) in shape.iter().enumerate().rev() {
                    offsets[0] += rest % size * strides[0][axis];
                    offsets[1] += rest % size * strides[1][axis];
                    rest /= size;
                }
                expected.push(offsets);
            }
            let (mut visited, mut runs) = (Vec::new(), 0);
            for_each_run(shape, strides, |[a, b], [by_a, by_b], len| {
                runs += 1;
                visited.extend((0..len).map(|i| [a + i * by_a, b + i * by_b]));
            });
            assert_eq!(visited, expected, "{shape:?} {strides:?}");
            assert_eq!(runs, expected_runs, "{shape:?} {strides:?}");
        }
    }

    #[test]
    fn matmul_tiles_equal_adding_the_products_in_order() {
        fn check<T: Arith + std::fmt::Debug>(number: fn(usize) -> T) {
            for m in [1, 11, 12, 13, 14, 15, 16] {
                for (k, n) in [(1, 1), (3, 7), (5, 8), (4, 9), (17, 19)] {
                    let left: Vec<T> = (0..2 * m * k).map(number).collect();
                    let right: Vec<T> = (0..2 * k * n).map(|i| number(i + 5)).collect();
                    let starts = [(m * k, 0), (0, k * n)];
                    let result = matmul_values(&left, &right, (m, k, n), &starts).unwrap();
                    let mut expected = Vec::new();
                    for (left_start, right_start) in starts {
                        for (row, column) in (0..m).flat_map(|i| (0..n).map(move |j| (i, j))) {
                            expected.push((0..k).fold(T::ZERO, |sum, p| {
                                let value = left[left_start + row * k + p];
                                sum.add(value.mul(right[right_start + p * n + column]))
                            }));
                        }
                    }
                    // The text also shows the sign of a zero.
                    let (result, expected) = (format!("{result:?}"), format!("{expected:?}"));
                    assert_eq!(result, expected, "{m} x {k} x {n}");
                }
            }
        }
        // Thirds are rounded, so another order of adding would give other results.
        check(|i| ((i * 7 + 3) % 23) as f32 / 3.0 - 3.0);
        check(|i| ((i * 7 + 3) % 23) as f64 / 3.0 - 3.0);
        check(|i| (i as i64 * 7 + 3) % 23 - 11);
        check(|i| i % 3 == 0);
        check(|i| if i % 5 == 0 { -0.0 } else { (i % 7) as f32 });
    }

    #[test]
    fn packed_convolutions_equal_products_with_patches() {
        if !products::available() {
            return;
        }
        let number = |i: usize| ((i * 7 + 3) % 23) as f32 / 7.0 - 1.5;
        // (image, kernel, stride, dilation, padding, output)
        let cases = [
            ([3, 9, 11], [3, 3], [1, 1], [1, 1], [1, 1], [9, 11]),
            ([2, 40, 40], [3, 3], [1, 1], [1, 1], [0, 0], [38, 38]),
            ([5, 12, 40], [5, 3], [2, 3], [1, 1], [2, 1], [6, 14]),
            ([2, 9, 9], [3, 2], [1, 2], [3, 4], [3, 2], [9, 5]),
            ([40, 4, 4], [3, 3], [1, 1], [1, 1], [1, 1], [4, 4]),
            // Some elements of the filter never lie on the image.
            ([1, 2, 1], [5, 5], [1, 1], [1, 1], [4, 4], [6, 5]),
        ];
        for (image, kernel, stride, dilation, padding, output) in cases {
            let windows = Windows {
                batch: 3,
                image,
                kernel,
                stride,
                dilation,
                padding,
                output,
            };
            let (m, k) = (7, image[0] * kernel[0] * kernel[1]);
            let (n, pixels) = (output[0] * output[1], image.iter().product::<usize>());
            let input: Vec<f32> = (0..3 * pixels).map(number).collect();
            let filters: Vec<f32> = (0..m * k).map(|i| number(i + 5)).collect();
            let result = windows.convolve(&input, &filters, 1, false).unwrap();
            let patches = Storage::Cpu(CpuData::Float32(input)).take_windows(&windows);
            let Storage::Cpu(CpuData::Float32(patches)) = patches.unwrap() else {
                unreachable!("the dtype is kept");
            };
            let mut expected = vec![0.0; 3 * m * n];
            for (expected, patches) in expected.chunks_mut(m * n).zip(patches.chunks(k * n)) {
                products::add_product(expected, &filters, patches, (m, k, n), [false; 2]).unwrap();
            }
            assert!(result == expected, "{image:?} {kernel:?}");
        }
    }

    #[test]
    fn sums_of_products_for_all_shapes() {
        let numbers = |len: usize| -> Vec<f32> { (0..len).map(|i| (i * 7 % 11) as f32).collect() };
        let k = 50;
        for (m, n) in [(40, 300), (300, 40), (1, 7), (7, 1)] {
            for count in [0, 1, 3] {
                let (left, right) = (numbers(count * m * k), numbers(count * n * k));
                let mut expected = vec![0.0; m * n];
                for (place, sum) in expected.iter_mut().enumerate() {
                    for index in 0..count {
                        let left = &left[(index * m + place / n) * k..][..k];
                        let right = &right[(index * n + place % n) * k..][..k];
                        // Whole numbers, so that every order of adding gives the same.
                        *sum += left.iter().zip(right).map(|(a, b)| a * b).sum::<f32>();
                    }
                }
                let [left, right] = [left, right].map(|x| Storage::Cpu(CpuData::Float32(x)));
                let sum = left.matmul_sum(&right, (m, k, n), count).unwrap();
                assert_eq!(sum.is_some(), reads_flipped(DType::Float32, (m, k, n)));
                if let Some(Storage::Cpu(CpuData::Float32(sum))) = sum {
                    assert!(sum == expected, "{count} times {m} x {k} x {n}");
                }
            }
        }
    }

    #[test]
    fn zeroed_storage_is_initialized_and_checked() {
        assert!(reserve_zeroed::<f32>(0).unwrap().is_empty());
        for len in [1, 64, 4096, 65536] {
            let mut values = reserve_zeroed::<f32>(len).unwrap();
            assert_eq!(values.len(), len);
            assert_eq!(values.capacity(), len);
            assert!(values.iter().all(|value| value.to_bits() == 0));
            values[len - 1] = 1.0;
            assert_eq!(values[len - 1], 1.0);
        }
        assert!(reserve_zeroed::<f32>(usize::MAX).is_err());
        assert!(
            reserve_zeroed::<bool>(4)
                .unwrap()
                .iter()
                .all(|value| !value)
        );
        assert!(
            reserve_zeroed::<i64>(4)
                .unwrap()
                .iter()
                .all(|&value| value == 0)
        );
        assert!(
            reserve_zeroed::<f64>(4)
                .unwrap()
                .iter()
                .all(|value| value.to_bits() == 0)
        );
    }

    #[test]
    fn filling_negative_zero_preserves_its_sign() {
        let storage = Storage::filled(Device::Cpu, 4, -0.0f32).unwrap();
        assert!(
            storage
                .cpu_values::<f32>()
                .unwrap()
                .iter()
                .all(|v| v.to_bits() == (-0.0f32).to_bits())
        );
    }

    fn storage(values: &[i64]) -> SharedStorage {
        Storage::from_host(values.to_vec(), Device::Cpu).into()
    }

    fn values(storage: &SharedStorage) -> Vec<i64> {
        storage.read().cpu_values::<i64>().unwrap().to_vec()
    }

    #[test]
    fn clones_share_writes_but_snapshots_do_not_change() {
        let original = storage(&[1, 2, 3]);
        let (alias, snapshot) = (original.clone(), original.read());
        let nines = storage(&[9]).read();
        original
            .write(|output| output.scatter(&[1], &nines, &[0]))
            .unwrap();
        assert_eq!(values(&alias), [1, 9, 3]);
        assert!(alias.is_same(&original) && !alias.is_same(&storage(&[1, 9, 3])));
        assert_eq!(snapshot.cpu_values::<i64>().unwrap(), [1, 2, 3]);
    }

    #[test]
    fn writes_without_snapshots_happen_in_place() {
        let original = storage(&[1, 2, 3]);
        let address = original.read().cpu_values::<i64>().unwrap().as_ptr();
        original
            .write(|output| output.scatter(&[0], &storage(&[7]).read(), &[0]))
            .unwrap();
        assert_eq!(values(&original), [7, 2, 3]);
        assert_eq!(
            original.read().cpu_values::<i64>().unwrap().as_ptr(),
            address
        );
    }

    #[test]
    fn concurrent_writes_are_all_kept() {
        let shared = storage(&[0; 8]);
        std::thread::scope(|scope| {
            for slot in 0..8 {
                let shared = &shared;
                scope.spawn(move || {
                    for value in 1..=100 {
                        let value = storage(&[value]).read();
                        shared
                            .write(|output| output.scatter(&[slot], &value, &[0]))
                            .unwrap();
                        assert_eq!(shared.read().len(), 8);
                    }
                });
            }
        });
        assert_eq!(values(&shared), [100; 8]);
    }
}
