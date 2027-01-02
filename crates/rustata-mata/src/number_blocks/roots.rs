//! Fuse an increasing integer counter, an optional invariant scale, sqrt
//! and an ordered sum. No intermediate lane can escape the block.
use super::{Arithmetic, BLOCK, BlockEnd, Blocks, Change, Held, Link, ListFunction, Op, Value};
use crate::number_loops::{Compare, Function, Place, Stop, Surroundings};
use crate::value::{MAX_MATA_DOUBLE, MataReal};
use pulp::{Arch, Simd, WithSimd};

#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct RootSum {
    counter: Place,
    limit: Place,
    inclusive: bool,
    scale: Option<Place>,
    total: Place,
    call: u16,
}

impl RootSum {
    // Match def-use chains before lane numbers are recycled. Only the
    // counter and the final sum may be live on exit.
    pub(super) fn recognize(blocks: &Blocks) -> Option<Self> {
        let [
            Op::Count {
                before,
                after,
                place: counter,
                by: Value::Exactly(1.0),
                is_minus: false,
            },
            Op::Stay {
                how: how @ (Compare::Less | Compare::LessEqual),
                a: Value::Lane(test),
                b: Value::At(limit),
            },
            ref product @ ..,
            Op::Call {
                dst: root,
                call,
                x: Value::Lane(input),
                y: None,
                mask: None,
            },
            Op::Running {
                dst: result,
                place: total,
                links: (0, 1),
            },
        ] = *blocks.ops.as_slice()
        else {
            return None;
        };
        let [
            Link {
                change: Change::First(Arithmetic::Add) | Change::Second(Arithmetic::Add),
                by: Value::Lane(term),
                mask: None,
            },
        ] = *blocks.links.as_slice()
        else {
            return None;
        };
        if test != before
            || term != root
            || blocks.functions[call as usize] != ListFunction::Sqrt
            || blocks.ends.len() != 2
            || counter == total
            || ![(counter, after), (total, result)]
                .iter()
                .all(|&(place, lane)| {
                    blocks.ends.iter().any(|end| {
                        end.mask.is_none()
                            && end.place == place
                            && end.held == Held::Number(Value::Lane(lane))
                    })
                })
        {
            return None;
        }
        let scale = match *product {
            [] if input == before => None,
            [
                Op::Arithmetic {
                    how: Arithmetic::Multiply,
                    dst,
                    a: Value::At(p),
                    b: Value::Lane(i),
                }
                | Op::Arithmetic {
                    how: Arithmetic::Multiply,
                    dst,
                    b: Value::At(p),
                    a: Value::Lane(i),
                },
            ] if dst == input && i == before => Some(p),
            _ => return None,
        };
        Some(Self {
            counter,
            limit,
            inclusive: how == Compare::LessEqual,
            scale,
            total,
            call,
        })
    }

    pub(super) fn run(
        self,
        n: usize,
        values: &mut [MataReal],
        around: &Surroundings<'_>,
        stop: &mut Stop,
    ) -> Option<BlockEnd> {
        let read = |p: Place| values[p as usize].to_stata_double();
        let first = read(self.counter);
        let limit = read(self.limit);
        let scale = self.scale.map_or(1.0, read);
        let start = read(self.total);
        // Prove every counter increment exact, every product nonnegative
        // and representable. Let the ordinary block resolve partial tails,
        // shadowed functions and all exceptional operands.
        if n == 0
            || !matches!(around.calls[self.call as usize], Some(Function::OfReals(_)))
            || first < 1.0
            || first > ((1u64 << 53) - BLOCK as u64) as f64
            || first.fract() != 0.0
            || limit > MAX_MATA_DOUBLE
            || !(0.0..=MAX_MATA_DOUBLE).contains(&scale)
            || start.abs() > MAX_MATA_DOUBLE
        {
            return None;
        }
        let last = first + (n - 1) as f64;
        if last > limit || (!self.inclusive && last == limit) || last * scale > MAX_MATA_DOUBLE {
            return None;
        }
        let sum = Arch::new().dispatch(Accumulate {
            first,
            scale,
            start,
            n,
        });
        // All terms are nonnegative. If the last addition is in range,
        // so was every prefix. No state has been changed on fallback.
        if !(-MAX_MATA_DOUBLE..=MAX_MATA_DOUBLE).contains(&sum) {
            return None;
        }
        values[self.counter as usize] = MataReal::new(first + n as f64);
        values[self.total as usize] = MataReal::new(sum);
        stop.called |= 1 << self.call;
        Some(BlockEnd {
            count: n,
            is_end: false,
            met: None,
            calls: 0,
        })
    }
}

struct Accumulate {
    first: f64,
    scale: f64,
    start: f64,
    n: usize,
}

impl WithSimd for Accumulate {
    type Output = f64;

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) -> f64 {
        const OFFSETS: [f64; BLOCK] = {
            let mut values = [0.0; BLOCK];
            let mut i = 0;
            while i < BLOCK {
                values[i] = i as f64;
                i += 1;
            }
            values
        };
        let first = simd.splat_f64s(self.first);
        let scale = simd.splat_f64s(self.scale);
        let mut sum = self.start;
        let (groups, tail) = S::as_simd_f64s(&OFFSETS[..self.n]);
        for &offset in groups {
            let x = simd.add_f64s(first, offset);
            let terms = simd.sqrt_f64s(simd.mul_f64s(scale, x));
            // Horizontal SIMD reductions would change the summation tree.
            let lanes: &[f64] = bytemuck::cast_slice(std::slice::from_ref(&terms));
            for &term in lanes {
                sum += term;
            }
        }
        for &offset in tail {
            sum += (self.scale * (self.first + offset)).sqrt();
        }
        sum
    }
}

#[test]
fn every_simd_tail_preserves_the_scalar_sum() {
    for (first, scale, start) in [
        (1.0, 0.1, 0.0),
        (127.0, 0.0, -0.0),
        (257.0, 1.25, 1e17),
        (4096.0, 1e-200, 0.0),
        (8192.0, 1.0, -1e17),
    ] {
        let mut expected: f64 = start;
        for n in 1..=BLOCK {
            expected += (scale * (first + (n - 1) as f64)).sqrt();
            let actual = Arch::new().dispatch(Accumulate {
                first,
                scale,
                start,
                n,
            });
            assert_eq!(actual.to_bits(), expected.to_bits(), "n={n}, scale={scale}");
        }
    }
}
