//! Lists of the members of each group.

use crate::parallel::for_each_task;

/// The members of all groups in one list, group after group, in the order in which they came. One
/// growing list for each of many small groups takes several times as long.
pub(crate) struct ByGroup<T> {
    members: Vec<T>,
    /// Where each group begins, and the end of the last one.
    starts: Vec<usize>,
}

/// So many members make a task for a thread.
const TASK: usize = 16_384;

impl<T: Copy + Default + Send> ByGroup<T> {
    /// `members` gives the number of the group, below `n_groups`, and the member. It is gone
    /// through twice.
    pub(crate) fn new(n_groups: usize, members: impl Iterator<Item = (usize, T)> + Clone) -> Self {
        let mut starts = vec![0; n_groups + 1];
        for (group, _) in members.clone() {
            starts[group + 1] += 1;
        }
        for group in 0..n_groups {
            starts[group + 1] += starts[group];
        }
        let mut list = vec![T::default(); starts[n_groups]];
        let mut next = starts.clone();
        for (group, member) in members {
            list[next[group]] = member;
            next[group] += 1;
        }
        Self {
            members: list,
            starts,
        }
    }

    /// The members of all groups.
    pub(crate) fn members(&self) -> &[T] {
        &self.members
    }

    /// The groups in their order, also those without members.
    pub(crate) fn iter(&self) -> impl Iterator<Item = &[T]> {
        self.starts
            .windows(2)
            .map(|ends| &self.members[ends[0]..ends[1]])
    }

    /// Calls `f` with the members of each group that has some, on up to `threads` threads.
    pub(crate) fn for_each_group(&mut self, threads: usize, f: impl Fn(&mut [T]) + Sync) {
        let several = threads > 1 && self.members.len() >= 2 * TASK;
        let task = if several { TASK } else { usize::MAX };
        let mut tasks = Vec::new();
        let (mut rest, mut from) = (self.members.as_mut_slice(), 0);
        let mut first = 0;
        for last in 1..self.starts.len() {
            let len = self.starts[last] - from;
            if len >= task || last + 1 == self.starts.len() {
                let (part, behind) = std::mem::take(&mut rest).split_at_mut(len);
                tasks.push((part, &self.starts[first..=last]));
                (rest, from, first) = (behind, self.starts[last], last);
            }
        }
        for_each_task(
            threads,
            tasks,
            |(mut part, starts): (&mut [T], &[usize])| {
                for ends in starts.windows(2) {
                    let (group, behind) = part.split_at_mut(ends[1] - ends[0]);
                    if !group.is_empty() {
                        f(group);
                    }
                    part = behind;
                }
            },
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn members_stay_in_their_group_and_order() {
        for (rows, n_groups) in [
            (0, 0),
            (0, 3),
            (7, 1),
            (50, 60),
            (90_000, 7),
            (90_000, 30_000),
        ] {
            // Some groups in between and at both ends have no members.
            let group = |row: usize| match row * row % n_groups.max(1) {
                0 | 2 => n_groups / 2,
                group => group,
            };
            let mut lists = vec![Vec::new(); n_groups];
            for row in 0..rows {
                lists[group(row)].push(row);
            }
            let mut groups = ByGroup::new(n_groups, (0..rows).map(|row| (group(row), row)));
            assert!(groups.iter().eq(lists.iter().map(Vec::as_slice)));
            for threads in [1, 4] {
                groups.for_each_group(threads, |group| {
                    let len = group.len();
                    for (place, member) in group.iter_mut().enumerate() {
                        *member += place * len;
                    }
                });
                for list in &mut lists {
                    let len = list.len();
                    for (place, member) in list.iter_mut().enumerate() {
                        *member += place * len;
                    }
                }
                assert!(groups.iter().eq(lists.iter().map(Vec::as_slice)));
            }
        }
    }
}
