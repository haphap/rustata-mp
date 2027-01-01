//! What a dataset has worked out about its cells and keeps for the next time.

use std::cell::RefCell;
use std::fmt;

/// Something that a dataset finds again from its cells whenever it is gone. A copy of the data starts
/// without it, and it does not matter for whether two datasets are equal. Whoever puts something here
/// notes the token of the cells it is about ([`super::StataVariable::cells_epoch`]).
#[derive(Default)]
pub(super) struct Derived<T>(pub(super) RefCell<T>);

impl<T: Default> Clone for Derived<T> {
    fn clone(&self) -> Self {
        Self::default()
    }
}

impl<T> PartialEq for Derived<T> {
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}

impl<T> fmt::Debug for Derived<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Derived")
    }
}
