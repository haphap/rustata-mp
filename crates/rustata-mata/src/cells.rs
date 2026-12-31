//! The allocation stays a normal Vec. Only the visible, contiguous window
//! needs cache-line alignment. No change to the process allocator or row stride.
use crate::value::MataReal;
use std::ops::{Deref, DerefMut};

const LINE: usize = 64;
const EXTRA: usize = LINE / size_of::<MataReal>() - 1;

// Leave short vectors, drop types and the constrained wasm heap alone.
pub(super) const fn padding<T>(len: usize) -> usize {
    if !cfg!(target_arch = "wasm32")
        && size_of::<T>() == 8
        && align_of::<T>() == 8
        && !std::mem::needs_drop::<T>()
        && len >= 512
    {
        EXTRA
    } else {
        0
    }
}

/// A zero offset means ordinary Vec storage. With a nonzero offset the
/// initialized elements live in spare capacity, and the Vec has length
/// zero. Only types with no drop glue may use this representation.
#[derive(Debug)]
pub(super) struct Cells<T> {
    storage: Vec<T>,
    start: u8,
    len: usize,
}

impl<T> Cells<T> {
    pub(super) fn new(mut storage: Vec<T>) -> Self {
        let len = storage.len();
        let start = offset(&mut storage);
        if start != 0 {
            // SAFETY: offset reserved at least start extra slots. Relocate
            // the live range (possibly overlapping) and hide the old range
            // from Vec. No element is duplicated or dropped.
            unsafe {
                let ptr = storage.as_mut_ptr();
                ptr.copy_to(ptr.add(start), len);
                storage.set_len(0);
            }
        }
        Self {
            storage,
            start: start as u8,
            len,
        }
    }

    pub(super) fn into_vec(mut self) -> Vec<T> {
        self.unshift();
        self.storage
    }

    fn unshift(&mut self) {
        if self.start != 0 {
            // SAFETY: inverse of new, before exposing the Vec to its owner.
            unsafe {
                let ptr = self.storage.as_mut_ptr();
                ptr.add(self.start as usize).copy_to(ptr, self.len);
                self.storage.set_len(self.len);
            }
            self.start = 0;
        }
    }

    pub(super) fn append(
        &mut self,
        more: &[T],
        shape: (usize, usize),
    ) -> crate::error::MataResult<()>
    where
        T: Clone,
    {
        let len = self.len + more.len();
        let spare = more.len().max(self.len / 4);
        // Grow geometrically as before. Never expose the shifted Vec to
        // reserve: a realloc may preserve only its initialized prefix.
        if self.storage.capacity() - (self.start as usize) < len {
            self.unshift();
            if self
                .storage
                .try_reserve_exact(spare.saturating_add(padding::<T>(len)))
                .is_err()
            {
                let mut exact = crate::value::alloc_elements(shape.0, shape.1)?;
                exact.append(&mut self.storage);
                self.storage = exact;
            }
        }
        if self.start == 0 {
            self.storage.extend_from_slice(more);
            *self = Self::new(std::mem::take(&mut self.storage));
        } else {
            // A shifted range has no drop glue. Grow it without moving
            // previous rows. A panicking Clone leaves the old range valid.
            for (slot, item) in self.storage.spare_capacity_mut()[self.start as usize + self.len..]
                .iter_mut()
                .zip(more)
            {
                slot.write(item.clone());
            }
            self.len = len;
        }
        Ok(())
    }
}

// Recheck after reserve. A tight heap must still accept a matrix that
// fits without padding; all SIMD loads also support unaligned addresses.
fn offset<T>(v: &mut Vec<T>) -> usize {
    let extra = padding::<T>(v.len());
    if extra == 0 || v.as_ptr().align_offset(LINE) == 0 || v.try_reserve_exact(extra).is_err() {
        return 0;
    }
    let start = v.as_ptr().align_offset(LINE);
    if start <= extra { start } else { 0 }
}

impl Cells<MataReal> {
    /// Skip the move when a kernel will overwrite the entire destination.
    pub(super) fn output(mut storage: Vec<MataReal>) -> Self {
        let len = storage.len();
        let start = offset(&mut storage);
        if start != 0 {
            let fill = if cfg!(debug_assertions) {
                MataReal::MISSING
            } else {
                MataReal::ZERO
            };
            storage.resize(len + start, fill);
            // SAFETY: all slots were initialized above. Keep the values alive
            // in the shifted range, exactly as in new.
            unsafe { storage.set_len(0) };
        }
        Self {
            storage,
            start: start as u8,
            len,
        }
    }

    pub(super) fn recycle(mut self) -> Vec<MataReal> {
        if self.start != 0 {
            // SAFETY: the active range is initialized. Restore the small
            // prefix too so scratch users can read all len slots safely.
            for slot in &mut self.storage.spare_capacity_mut()[..self.start as usize] {
                slot.write(MataReal::ZERO);
            }
            unsafe { self.storage.set_len(self.len) };
        }
        self.storage
    }
}

impl<T> Deref for Cells<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        if self.start == 0 {
            return &self.storage;
        }
        // SAFETY: the one initialized range is in bounds and shared.
        unsafe {
            std::slice::from_raw_parts(self.storage.as_ptr().add(self.start as usize), self.len)
        }
    }
}
impl<T> DerefMut for Cells<T> {
    fn deref_mut(&mut self) -> &mut [T] {
        if self.start == 0 {
            return &mut self.storage;
        }
        // SAFETY: same range as deref, exclusively borrowed.
        unsafe {
            std::slice::from_raw_parts_mut(
                self.storage.as_mut_ptr().add(self.start as usize),
                self.len,
            )
        }
    }
}
