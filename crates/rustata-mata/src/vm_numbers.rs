//! Moves the variables of a loop into the list of numbers of [`crate::number_loops`], and back.

use crate::bytecode::BytecodeFunc;
use crate::error::MataResult;
use crate::host::MataHost;
use crate::number_loops::{
    Call, Cells, Function, Holds, NumberLoop, Part, Plan, Stop, Surroundings, before,
};
use crate::value::{MataReal, MataValue, Matrix, RealMatrix, ViewHandle, ViewKind};

use super::{BcExecScratch, BcReg, CachedCallee, MataVm};

/// Views with more cells are not copied: whoever uses one may not have the memory for a matrix.
const MOST_VIEW_CELLS: usize = 1 << 24;

const MOST_VIEW_COPIES: usize = 64;

/// The cells of a matrix that a loop reads, if it reads any, and the shape.
type ReadCells = (Option<RealMatrix>, (usize, usize));

/// A copy of the cells of a view, or of its only column that is needed.
#[derive(Debug, Clone)]
struct ViewCopy {
    view: ViewHandle,
    /// Counted from 0; `None` for all columns.
    column: Option<usize>,
    /// The revision of the data.
    revision: u64,
    cells: RealMatrix,
}

/// The cells of views (`st_view()`) that loops read, until the data change, a Stata command runs or
/// the run of Mata ends.
#[derive(Debug, Clone, Default)]
pub(super) struct ViewCopies {
    list: Vec<ViewCopy>,
}

impl ViewCopies {
    pub(super) fn clear(&mut self) {
        self.list.clear();
    }

    fn find(&self, view: &ViewHandle, column: Option<usize>) -> Option<&ViewCopy> {
        let of = |column| {
            (self.list.iter()).find(move |copy| copy.column == column && copy.view == *view)
        };
        of(column).or_else(|| column.and_then(|_| of(None)))
    }

    /// How many cells have to be copied for [`Self::cells_of`]. `None` for a view of strings.
    fn missing_cells(&self, view: &ViewHandle, column: Option<usize>) -> Option<usize> {
        if self.find(view, column).is_some() {
            return Some(0);
        }
        let cells = (view.rows()).checked_mul(column.map_or(view.cols(), |_| 1))?;
        (view.kind() == ViewKind::Numeric).then_some(cells)
    }

    /// The cells of `view`, or at least those of its `column`, and which column that is there,
    /// counted from 1. `None` if the bytecode is to read them: it gives the errors of views.
    fn cells_of(
        &mut self,
        host: &dyn MataHost,
        view: &ViewHandle,
        column: Option<usize>,
    ) -> Option<(RealMatrix, usize)> {
        if let Some(copy) = self.find(view, column) {
            let number = match (copy.column, column) {
                (None, Some(column)) => column + 1,
                _ => 1,
            };
            return Some((copy.cells.clone(), number));
        }
        let columns = column.map(|column| [column]);
        let columns = columns.as_ref().map(<[usize; 1]>::as_slice);
        let Ok(MataValue::RealMatrix(cells)) = host.view_read(view, None, columns) else {
            return None;
        };
        #[cfg(test)]
        tests::COPIED.with_borrow_mut(|copied| copied.push(cells.len()));
        let in_use: usize = self.list.iter().map(|copy| copy.cells.len()).sum();
        if in_use + cells.len() > MOST_VIEW_CELLS || self.list.len() == MOST_VIEW_COPIES {
            self.list.clear();
        }
        self.list.push(ViewCopy {
            view: view.clone(),
            column,
            revision: host.dataset_revision(),
            cells: cells.clone(),
        });
        Some((cells, 1))
    }
}

impl MataVm {
    /// Make the next passes of the loop that the instruction at `pc` leads back to the start of, if
    /// its translation is due and its variables are what that needs. Returns the instruction that
    /// goes on. A loop that writes to a matrix that `is_collected` stays in the bytecode.
    #[inline]
    pub(super) fn bc_number_loop(
        &mut self,
        host: &mut dyn MataHost,
        fn_id: u32,
        bf: &BytecodeFunc,
        sc: &mut BcExecScratch,
        pc: usize,
        is_collected: impl Fn(u16) -> bool,
    ) -> MataResult<Option<usize>> {
        let Some(number_loop) = bf.number_loops.at(pc) else {
            return Ok(None);
        };
        if !number_loop.is_due() {
            return Ok(None);
        }
        let Some(plan) = number_loop.plan(bf) else {
            return Ok(None);
        };
        if plan.own.iter().any(|&local| is_collected(local)) {
            return Ok(None);
        }
        let stop = self.bc_run_plan(host, fn_id, bf, sc, number_loop, plan)?;
        number_loop.has_made(stop.map_or(0, |stop| stop.passes));
        Ok(stop.map(|stop| plan.exits[stop.exit as usize].pc as usize))
    }

    #[inline(never)]
    fn bc_run_plan(
        &mut self,
        host: &mut dyn MataHost,
        fn_id: u32,
        bf: &BytecodeFunc,
        sc: &mut BcExecScratch,
        number_loop: &NumberLoop,
        plan: &Plan,
    ) -> MataResult<Option<Stop>> {
        if !self.bc_are_separate(sc, plan) {
            return Ok(None);
        }
        let mut memory = std::mem::take(&mut self.loop_memory);
        let numbers = &mut memory.numbers;
        numbers.clear();
        for holds in &plan.numbers {
            let number = match *holds {
                Holds::Local(local) => match self.bc_reg_as_real(&sc.regs, local) {
                    Some(number) => number,
                    None => break,
                },
                Holds::Constant(k) => bf.const_reals[k as usize],
                Holds::Temporary | Holds::Column => MataReal::ZERO,
            };
            numbers.push(number);
        }
        let is_ready = numbers.len() == plan.numbers.len();
        let read = is_ready.then(|| self.bc_matrices_to_read(host, sc, number_loop, plan, numbers));
        let own = match &read {
            Some(Some(_)) => self.bc_take_matrices(sc, &plan.own)?,
            _ => None,
        };
        let (Some(Some(read)), Some(mut own)) = (read, own) else {
            self.loop_memory = memory;
            return Ok(None);
        };

        let missing: Vec<_> = own.iter().map(RealMatrix::missing_state).collect();
        let shapes: Vec<_> = own.iter().map(RealMatrix::shape).collect();
        let changeable: MataResult<Vec<_>> = own.iter_mut().map(RealMatrix::try_make_mut).collect();
        // Without memory for a copy of a shared matrix, the assignment fails as it does otherwise.
        let stop = changeable.ok().map(|changeable| {
            let mut around = Surroundings {
                read: (read.iter())
                    .map(|(m, shape)| {
                        let cells = m.as_ref().map(RealMatrix::as_slice);
                        Cells::new(cells.unwrap_or_default(), *shape)
                    })
                    .collect(),
                own: (changeable.into_iter().zip(shapes))
                    .map(|(cells, shape)| Cells::new(cells, shape))
                    .collect(),
                calls: (plan.calls.iter())
                    .map(|call| self.bc_function_of(fn_id, bf, call))
                    .collect(),
            };
            plan.run(&mut memory, &mut around, &|| host.is_interrupted())
        });
        for ((m, before), &local) in own.into_iter().zip(missing).zip(&plan.own) {
            if stop.is_some_and(|stop| !stop.wrote_missing) {
                m.keep_missing_state(before);
            }
            self.bc_give_matrix(sc, local, m)?;
        }
        let Some(stop) = stop else {
            self.loop_memory = memory;
            return Ok(None);
        };

        for &(local, place) in &plan.changed {
            let number = memory.numbers[place as usize];
            if let BcReg::Slot(id) = sc.regs[local as usize] {
                if !self.slots.try_set_real_scalar_in_place(id, number)? {
                    self.write_local_slot(id, MataValue::RealMatrix(Matrix::scalar(number)))?;
                }
            } else {
                sc.regs[local as usize] = BcReg::Real(number);
            }
        }
        for &(reg, place) in &plan.exits[stop.exit as usize].temporaries {
            let number = BcReg::Real(memory.numbers[place as usize]);
            let old = std::mem::replace(&mut sc.regs[reg as usize], number);
            self.bc_recycle_reg(old);
        }
        self.loop_memory = memory;
        for (i, call) in plan.calls.iter().enumerate() {
            if stop.called & (1 << i) != 0
                && let Some(entry) = self.bc_known_builtin(fn_id, call.callee_idx)
            {
                self.trace_builtin_call(host, entry.id, entry.name);
            }
        }
        Ok(Some(stop))
    }

    /// Whether nothing that the loop changes has a second name in it, as `x` has in `f(x, x)`.
    fn bc_are_separate(&self, sc: &BcExecScratch, plan: &Plan) -> bool {
        let locals = plan.numbers.iter().filter_map(|holds| match *holds {
            Holds::Local(local) => Some(local),
            _ => None,
        });
        let mut slots = Vec::new();
        let read = plan.read.iter().map(|read| read.local);
        for local in locals.chain(read).chain(plan.own.iter().copied()) {
            if let BcReg::Slot(id) = sc.regs[local as usize] {
                let changes =
                    plan.own.contains(&local) || plan.changed.iter().any(|&(of, _)| of == local);
                let is_shared = |&(other, also_changes)| other == id && (changes || also_changes);
                if self.attached_member_loc(id).is_some() || slots.iter().any(is_shared) {
                    return false;
                }
                slots.push((id, changes));
            }
        }
        true
    }

    /// What the loop reads of the matrices that it does not change: cells that they share with the
    /// variables, or copies of views, and shapes. The places of columns in `numbers` are set.
    /// `None` if a variable holds something else, or if the bytecode is to read a view: to copy it
    /// has to be worth it.
    fn bc_matrices_to_read(
        &mut self,
        host: &dyn MataHost,
        sc: &BcExecScratch,
        lp: &NumberLoop,
        plan: &Plan,
        numbers: &mut [MataReal],
    ) -> Option<Vec<ReadCells>> {
        let mut copies = std::mem::take(&mut self.view_copies);
        let now = host.dataset_revision();
        copies.list.retain(|copy| copy.revision == now);
        let read = self.bc_read_with(&mut copies, host, sc, lp, plan, numbers);
        self.view_copies = copies;
        read
    }

    fn bc_read_with(
        &self,
        copies: &mut ViewCopies,
        host: &dyn MataHost,
        sc: &BcExecScratch,
        lp: &NumberLoop,
        plan: &Plan,
        numbers: &mut [MataReal],
    ) -> Option<Vec<ReadCells>> {
        // Without such a column, there is nothing to copy.
        let column = |view: &ViewHandle, part: Part, numbers: &[MataReal]| match part {
            Part::Column { col, .. } => {
                before(numbers[col as usize], view.cols() as f64 + 1.0).map(Some)
            }
            Part::Size | Part::All => Some(None),
        };
        let mut missing = 0usize;
        for read in &plan.read {
            if let MataValue::View(view) = self.bc_matrix(sc, read.local)?
                && read.part != Part::Size
            {
                let column = column(view, read.part, numbers)?;
                missing = missing.checked_add(copies.missing_cells(view, column)?)?;
            }
        }
        if missing > 0 && (missing > MOST_VIEW_CELLS || !lp.can_copy(missing)) {
            return None;
        }
        let mut found = Vec::with_capacity(plan.read.len());
        for read in &plan.read {
            let value = self.bc_matrix(sc, read.local)?;
            let (cells, number) = match (value, read.part) {
                (MataValue::RealMatrix(_) | MataValue::View(_), Part::Size) => {
                    found.push((None, value.shape()));
                    continue;
                }
                (MataValue::RealMatrix(m), Part::All) => (m.clone(), MataReal::ONE),
                (MataValue::RealMatrix(m), Part::Column { col, .. }) => {
                    (m.clone(), numbers[col as usize])
                }
                (MataValue::View(view), part) => {
                    let column = column(view, part, numbers)?;
                    let (cells, number) = copies.cells_of(host, view, column)?;
                    (cells, MataReal::new(number as f64))
                }
                _ => return None,
            };
            if let Part::Column { place, .. } = read.part {
                numbers[place as usize] = number;
            }
            let shape = cells.shape();
            found.push((Some(cells), shape));
        }
        Some(found)
    }

    fn bc_matrix<'a>(&'a self, sc: &'a BcExecScratch, local: u16) -> Option<&'a MataValue> {
        match &sc.regs[local as usize] {
            BcReg::Value(value) => Some(value),
            BcReg::Slot(id) => self.slots.get(*id).ok(),
            BcReg::Real(_) | BcReg::Uninit => None,
        }
    }

    fn bc_real_matrix<'a>(&'a self, sc: &'a BcExecScratch, local: u16) -> Option<&'a RealMatrix> {
        match self.bc_matrix(sc, local)? {
            MataValue::RealMatrix(m) => Some(m),
            _ => None,
        }
    }

    /// The matrices in these variables, which are empty until [`Self::bc_give_matrix`]. `None`, and
    /// nothing is taken, if one of them holds something else.
    fn bc_take_matrices(
        &mut self,
        sc: &mut BcExecScratch,
        locals: &[u16],
    ) -> MataResult<Option<Vec<RealMatrix>>> {
        let is_matrix = |&local: &u16| self.bc_real_matrix(sc, local).is_some();
        if !locals.iter().all(is_matrix) {
            return Ok(None);
        }
        let mut taken = Vec::with_capacity(locals.len());
        for &local in locals {
            let value = match &mut sc.regs[local as usize] {
                BcReg::Value(value) => value,
                BcReg::Slot(id) => self.slots.get_mut(*id)?,
                BcReg::Real(_) | BcReg::Uninit => unreachable!("a matrix, as seen above"),
            };
            let MataValue::RealMatrix(m) = std::mem::take(value) else {
                unreachable!("a matrix, as seen above");
            };
            taken.push(m);
        }
        Ok(Some(taken))
    }

    fn bc_give_matrix(
        &mut self,
        sc: &mut BcExecScratch,
        local: u16,
        m: RealMatrix,
    ) -> MataResult<()> {
        let value = match &mut sc.regs[local as usize] {
            BcReg::Slot(id) => self.slots.get_mut(*id)?,
            BcReg::Value(value) => value,
            BcReg::Real(_) | BcReg::Uninit => unreachable!("the matrix was taken from there"),
        };
        *value = MataValue::RealMatrix(m);
        Ok(())
    }

    fn bc_known_builtin(
        &self,
        fn_id: u32,
        callee_idx: u16,
    ) -> Option<&crate::stdlib::BuiltinEntry> {
        let callees = self.resolved_callees.get(fn_id as usize)?;
        match callees.get(callee_idx as usize)? {
            Some(CachedCallee::Builtin(entry)) => Some(entry),
            _ => None,
        }
    }

    /// The function that a loop means by `call`. Before the bytecode has called it once, nobody
    /// knows whether there is one of the user with this name.
    fn bc_function_of(&self, fn_id: u32, bf: &BytecodeFunc, call: &Call) -> Option<Function> {
        let entry = self.bc_known_builtin(fn_id, call.callee_idx)?;
        match call.size {
            Some(size) => {
                let name = bf.callee_names[call.callee_idx as usize].as_ref();
                (entry.name == name).then_some(Function::Size(size))
            }
            None => entry.of_reals[call.arguments as usize].map(Function::OfReals),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;

    use crate::host::MataHost;
    use crate::value::MataReal;
    use crate::vm::tests::TestHost;
    use crate::vm::{MataEngineMode, MataVm, RunOptions};

    thread_local! {
        /// The cells of each copy of a view.
        pub(super) static COPIED: RefCell<Vec<usize>> = const { RefCell::new(Vec::new()) };
    }

    const FUNCTIONS: &str = r#"
real scalar total(transmorphic matrix V) {
real scalar i, z
z = 0
for (i = 1; i <= rows(V); i++) if (!missing(V[i])) z = z + V[i] * i
return(z)
}
void again() {
real matrix V
V = .
st_view(V, ., "x")
st_numscalar("inner", total(V))
}
"#;

    /// Loops read a view as it is at that moment, whatever changes the data in between.
    #[test]
    fn loops_read_the_present_cells_of_a_view() {
        for (body, rc, copies) in [
            ("z = total(V)", 0, 1),
            ("for (k = 1; k <= 9; k++) z = z + total(V)", 0, 1),
            // Each pass changes the data.
            (
                "for (k = 1; k <= 9; k++) { z = z / 7 + total(V); V[k] = z; }",
                0,
                9,
            ),
            (
                "for (k = 1; k <= 9; k++) { z = z + total(V); st_store(., 1, V :+ k); }",
                0,
                9,
            ),
            (
                "for (k = 1; k <= 3; k++) { z = z + total(V); stata(\"replace x = x * 2\"); }",
                0,
                3,
            ),
            (
                "z = total(V); stata(\"mata: again()\"); z = z + total(V)",
                0,
                3,
            ),
            // Too few passes for so many cells.
            ("for (i = 1; i <= 8; i++) z = z + V[i]", 0, 0),
            ("for (i = 1; i <= 400; i++) z = z + V[i]", 3301, 1),
            ("for (i = 1; i <= 300; i++) z = z + V[i, 2]", 3301, 0),
            ("for (i = 1; i <= 300; i++) V[i] = V[301 - i] + 1", 0, 0),
            (
                "st_addobs(1); for (i = 1; i <= 300; i++) z = z + V[i]",
                3498,
                0,
            ),
            ("z = total(V); V = V[(1::40)]; z = z + total(V)", 0, 1),
        ] {
            let ends = [MataEngineMode::Ast, MataEngineMode::Bytecode].map(|engine| {
                let mut vm = MataVm::new();
                vm.set_engine_mode(engine);
                let mut column: Vec<_> = (0..300)
                    .map(|i| MataReal::new(f64::from(i) / 7.0))
                    .collect();
                column[4] = MataReal::MISSING;
                let mut host = TestHost {
                    column,
                    ..TestHost::default()
                };
                let text = format!(
                    "{FUNCTIONS}void f() {{
real scalar i, k, z
transmorphic matrix V
z = 0
V = .
st_view(V, ., \"x\")
{body}
st_numscalar(\"z\", z)
}}
f()
"
                );
                COPIED.take();
                let end = vm.run(&mut host, text.as_bytes(), &RunOptions::abort());
                let bits = |x: &MataReal| x.to_stata_double().to_bits();
                let scalars = ["z", "inner"].map(|name| {
                    let value = host.st_numscalar(name).unwrap();
                    value.map(|value| bits(&value))
                });
                let column: Vec<_> = host.column.iter().map(bits).collect();
                let rc = end.map_or_else(|e| e.stata_rc(), |()| 0);
                (rc, scalars, column)
            });
            assert_eq!(ends[0], ends[1], "{body}");
            assert_eq!((ends[1].0, COPIED.take().len()), (rc, copies), "{body}");
        }
    }

    /// Of a wide view, a loop gets the columns that it reads, and only the shape if that is all it
    /// asks for.
    #[test]
    fn loops_copy_no_more_of_a_view_than_they_read() {
        for (body, rc, copied) in [
            ("for (i = 1; i <= rows(V); i++) z = z + i", 0, vec![]),
            (
                "for (i = 1; i <= length(V); i++) z = z + cols(V) * x[mod(i, 9) + 1]",
                0,
                vec![],
            ),
            (
                "for (i = 1; i <= rows(V); i++) z = z + V[i, 3]",
                0,
                vec![300],
            ),
            (
                "for (i = 1; i <= rows(V); i++) z = z + V[i, 3] * V[i, k] - V[i, 3] + cols(V)",
                0,
                vec![300, 300],
            ),
            (
                "for (k = 1; k <= 5; k++) for (i = 1; i <= rows(V); i++) z = z * .5 + V[i, k]",
                0,
                vec![300, 300, 300, 300, 300],
            ),
            // The second column is there already, and later all of them are.
            (
                "for (i = 1; i <= 300; i++) z = z + V[i, 2]; for (i = 1; i <= 300; i++) z = z - V[i, 2] * V[i, 1]",
                0,
                vec![300, 300],
            ),
            (
                "for (i = 1; i <= 300; i++) z = z + V[i, mod(i, 5) + 1]; for (i = 1; i <= 300; i++) z = z - V[i, 4] / 3",
                0,
                vec![1_500],
            ),
            // The number of the column changes in the loop, is no number of a column, or is one of a
            // cell that no pass reads.
            (
                "for (i = 1; i <= 300; i++) { z = z + V[i, k]; k = mod(k, 5) + 1; }",
                0,
                vec![1_500],
            ),
            ("for (i = 1; i <= 300; i++) z = z + V[i, 6]", 3301, vec![]),
            (
                "for (i = 1; i <= 300; i++) { if (i > 300) z = V[i, 9]; z = z + V[i, 5.5]; }",
                0,
                vec![],
            ),
            (
                "for (i = 1; i <= 400; i++) z = z + V[i, 5]",
                3301,
                vec![300],
            ),
            // The same loop with a matrix.
            (
                "M = V; for (i = 1; i <= rows(M); i++) z = z + M[i, 3] * M[i, k] - cols(M)",
                0,
                vec![],
            ),
        ] {
            let ends = [MataEngineMode::Ast, MataEngineMode::Bytecode].map(|engine| {
                let mut vm = MataVm::new();
                vm.set_engine_mode(engine);
                let mut column: Vec<_> = (0..300)
                    .map(|i| MataReal::new(f64::from(i) / 7.0))
                    .collect();
                column[200] = MataReal::MISSING;
                let mut host = TestHost {
                    column,
                    view_cols: 5,
                    ..TestHost::default()
                };
                let text = format!(
                    "void f() {{
real scalar i, k, z
real colvector x
real matrix M
transmorphic matrix V
z = 0
k = 2
x = 1::9
V = .
st_view(V, ., \"x\")
{body}
st_numscalar(\"z\", z)
}}
f()
"
                );
                COPIED.take();
                let end = vm.run(&mut host, text.as_bytes(), &RunOptions::abort());
                let z = host.st_numscalar("z").unwrap();
                let rc = end.map_or_else(|e| e.stata_rc(), |()| 0);
                (rc, z.map(|z| z.to_stata_double().to_bits()))
            });
            assert_eq!(ends[0], ends[1], "{body}");
            assert_eq!((ends[1].0, COPIED.take()), (rc, copied), "{body}");
        }
    }
}
