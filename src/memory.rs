//! Keeps large blocks of memory that were freed, for the next step of a training.
//!
//! A step frees and needs the same sizes again and again. Systems tend to take large blocks back,
//! and the first write to every page of a new one is slow. Only the Python module uses this, so
//! that Rust programs can choose their own allocator.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::Mutex;

/// Sizes that are kept. Larger blocks are rare, and smaller ones are fast anyway.
const SMALLEST: usize = 1 << 20;
const LARGEST: usize = 1 << 28;
/// The most memory that is kept while nothing uses it.
const MOST: usize = 1 << 30;
const ALIGN: usize = 16;

pub(crate) struct Recycler {
    free: Mutex<Free>,
}

struct Free {
    /// Address and size, the oldest first.
    blocks: Vec<(usize, usize)>,
    total: usize,
}

/// The layout that is really used for a large block: similar sizes share one, with at most an
/// eighth more than needed. None for blocks that go straight to the system.
fn shared_layout(layout: Layout) -> Option<Layout> {
    let size = layout.size();
    if !(SMALLEST..=LARGEST).contains(&size) || layout.align() > ALIGN {
        return None;
    }
    let step = (1 << size.ilog2()) / 8;
    Layout::from_size_align(size.next_multiple_of(step), ALIGN).ok()
}

impl Recycler {
    pub(crate) const fn new() -> Self {
        let free = Free {
            blocks: Vec::new(),
            total: 0,
        };
        Self {
            free: Mutex::new(free),
        }
    }

    /// A kept block of this size. `try_lock`, because the lock may be held forever in a process
    /// made by `fork`; the system is asked instead.
    fn take(&self, size: usize) -> Option<*mut u8> {
        let mut free = self.free.try_lock().ok()?;
        // The newest one is most likely still in the cache of the processor.
        let index = free.blocks.iter().rposition(|block| block.1 == size)?;
        let (address, size) = free.blocks.remove(index);
        free.total -= size;
        Some(std::ptr::with_exposed_provenance_mut(address))
    }

    /// Keep a block. Returns false if that is not possible.
    fn keep(&self, pointer: *mut u8, size: usize) -> bool {
        let Ok(mut free) = self.free.try_lock() else {
            return false;
        };
        // Allocates little, which goes to the system and not back to this lock.
        if free.blocks.try_reserve(1).is_err() {
            return false;
        }
        while free.total + size > MOST {
            let (address, size) = free.blocks.remove(0);
            free.total -= size;
            // SAFETY: `alloc` got every kept block from the system with this size and alignment,
            // and nothing else refers to it.
            unsafe {
                let layout = Layout::from_size_align_unchecked(size, ALIGN);
                System.dealloc(std::ptr::with_exposed_provenance_mut(address), layout);
            }
        }
        free.blocks.push((pointer.expose_provenance(), size));
        free.total += size;
        true
    }
}

// SAFETY: every block comes from the system. `shared_layout` depends only on the layout, so a block
// goes back with the layout that it was made with. A block is either in use or in `free`.
unsafe impl GlobalAlloc for Recycler {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let Some(shared) = shared_layout(layout) else {
            // SAFETY: the caller keeps the promises of `alloc`.
            return unsafe { System.alloc(layout) };
        };
        self.take(shared.size())
            // SAFETY: the size is not 0.
            .unwrap_or_else(|| unsafe { System.alloc(shared) })
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let Some(shared) = shared_layout(layout) else {
            // SAFETY: the caller keeps the promises of `alloc_zeroed`.
            return unsafe { System.alloc_zeroed(layout) };
        };
        match self.take(shared.size()) {
            Some(pointer) => {
                // SAFETY: the block has at least this size, and only this call has it.
                unsafe { pointer.write_bytes(0, layout.size()) };
                pointer
            }
            // SAFETY: the size is not 0.
            None => unsafe { System.alloc_zeroed(shared) },
        }
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        let shared = shared_layout(layout);
        if shared.is_some_and(|shared| self.keep(pointer, shared.size())) {
            return;
        }
        // SAFETY: `alloc` made the block with this layout.
        unsafe { System.dealloc(pointer, shared.unwrap_or(layout)) };
    }

    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        // SAFETY: the caller promises that `size` is valid for this alignment.
        let wanted = unsafe { Layout::from_size_align_unchecked(size, layout.align()) };
        match (shared_layout(layout), shared_layout(wanted)) {
            // SAFETY: the system made this block with this layout.
            (None, None) => unsafe { System.realloc(pointer, layout, size) },
            (Some(old), Some(new)) if old == new => pointer,
            // SAFETY: the blocks are different, and both have room for the smaller size. The old
            // one is freed only if there is a new one.
            _ => unsafe {
                let new = self.alloc(wanted);
                if !new.is_null() {
                    new.copy_from_nonoverlapping(pointer, layout.size().min(size));
                    self.dealloc(pointer, layout);
                }
                new
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn layout(size: usize) -> Layout {
        Layout::from_size_align(size, 4).unwrap()
    }

    #[test]
    fn freed_blocks_are_used_again_and_zeroed() {
        let memory = Recycler::new();
        let (first, second) = (layout(3 << 20), layout((3 << 20) - 100));
        // SAFETY: every block is written within its size and freed once with its layout.
        unsafe {
            let block = memory.alloc(first);
            block.write_bytes(7, first.size());
            memory.dealloc(block, first);
            let again = memory.alloc_zeroed(second);
            assert_eq!(again, block);
            assert!((0..second.size()).all(|index| *again.add(index) == 0));
            // Growing within the block keeps it, and growing further keeps the contents.
            again.write_bytes(5, second.size());
            assert_eq!(memory.realloc(again, second, first.size()), again);
            let larger = memory.realloc(again, first, 9 << 20);
            assert!((0..second.size()).all(|index| *larger.add(index) == 5));
            let smaller = memory.realloc(larger, layout(9 << 20), 10);
            assert!((0..10).all(|index| *smaller.add(index) == 5));
            memory.dealloc(smaller, layout(10));
        }
        let free = memory.free.lock().unwrap();
        assert_eq!(free.blocks.len(), 2);
        assert_eq!(free.total, (3 << 20) + (9 << 20));
    }

    #[test]
    fn little_memory_is_kept() {
        let memory = Recycler::new();
        // Never written, so the system does not have to find real memory for these.
        // SAFETY: the size is not 0.
        let alloc = |_| unsafe { memory.alloc(layout(LARGEST)) };
        let blocks: Vec<_> = (0..6).map(alloc).collect();
        for block in blocks.into_iter().filter(|block| !block.is_null()) {
            // SAFETY: `alloc` made the block with this layout.
            unsafe { memory.dealloc(block, layout(LARGEST)) };
        }
        assert!(memory.free.lock().unwrap().total <= MOST);
        assert!(
            shared_layout(layout(LARGEST + 1)).is_none() && shared_layout(layout(100)).is_none()
        );
    }
}
