//! A name for a value that is made of everything in it.
//!
//! The value goes through its own `Serialize`, so a new field counts without anything to do here,
//! and numbers count bit by bit. This costs a fraction of writing the value as JSON.

use std::fmt;

use serde::ser::{self, Serialize, Serializer};

/// 128 bits (the steps of MurmurHash3) and the number of bytes that went in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Digest {
    halves: [u64; 2],
    /// About the size of the value in memory.
    pub(super) bytes: u64,
}

impl fmt::Display for Digest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let [a, b] = self.halves;
        write!(f, "{a:016x}{b:016x}")
    }
}

/// `None`: the value has no serialized form.
pub(super) fn digest(value: &impl Serialize) -> Option<Digest> {
    let mut hasher = Hasher::default();
    value.serialize(&mut hasher).ok()?;
    Some(hasher.finish())
}

const C1: u64 = 0x87c3_7b91_1142_53d5;
const C2: u64 = 0x4cf5_ad43_2745_937f;

#[derive(Default)]
struct Hasher {
    state: [u64; 2],
    /// Whether the next word goes into the second half.
    odd: bool,
    /// The bytes that do not fill a word yet, and how many bits they are.
    open: u64,
    open_bits: u32,
    bytes: u64,
}

impl Hasher {
    #[inline]
    fn word(&mut self, word: u64) {
        let [a, b] = &mut self.state;
        if self.odd {
            *b ^= word.wrapping_mul(C2).rotate_left(33).wrapping_mul(C1);
            *b = b.rotate_left(31).wrapping_add(*a);
            *b = b.wrapping_mul(5).wrapping_add(0x3849_5ab5);
        } else {
            *a ^= word.wrapping_mul(C1).rotate_left(31).wrapping_mul(C2);
            *a = a.rotate_left(27).wrapping_add(*b);
            *a = a.wrapping_mul(5).wrapping_add(0x52dc_e729);
        }
        self.odd = !self.odd;
    }

    #[inline]
    fn byte(&mut self, byte: u8) {
        self.bytes += 1;
        self.open |= u64::from(byte) << self.open_bits;
        self.open_bits += 8;
        if self.open_bits == 64 {
            let full = std::mem::take(&mut self.open);
            self.open_bits = 0;
            self.word(full);
        }
    }

    /// Eight bytes at once, wherever the last ones ended.
    #[inline]
    fn eight(&mut self, value: u64) {
        self.bytes += 8;
        if self.open_bits == 0 {
            self.word(value);
        } else {
            self.word(self.open | value << self.open_bits);
            self.open = value >> (64 - self.open_bits);
        }
    }

    /// The length goes first, so that two texts in a row have one reading.
    fn all(&mut self, bytes: &[u8]) {
        self.eight(bytes.len() as u64);
        let (words, rest) = bytes.as_chunks::<8>();
        words
            .iter()
            .for_each(|word| self.eight(u64::from_le_bytes(*word)));
        rest.iter().for_each(|&byte| self.byte(byte));
    }

    fn finish(mut self) -> Digest {
        let bytes = self.bytes;
        let open = self.open;
        self.word(open);
        if self.odd {
            self.word(0);
        }
        let mix = |mut x: u64| {
            x = (x ^ x >> 33).wrapping_mul(0xff51_afd7_ed55_8ccd);
            x = (x ^ x >> 33).wrapping_mul(0xc4ce_b9fe_1a85_ec53);
            x ^ x >> 33
        };
        let [mut a, mut b] = self.state.map(|half| half ^ bytes);
        a = a.wrapping_add(b);
        b = b.wrapping_add(a);
        (a, b) = (mix(a), mix(b));
        a = a.wrapping_add(b);
        b = b.wrapping_add(a);
        Digest {
            halves: [a, b],
            bytes,
        }
    }
}

/// What comes next, so that a value has one reading: `1` is not `Some(1)` or `[1]`.
#[derive(Clone, Copy)]
#[repr(u8)]
enum Mark {
    False,
    True,
    Unsigned,
    Signed,
    Float,
    Char,
    Text,
    Bytes,
    Nothing,
    Something,
    Unit,
    Variant,
    List,
    Fields,
    Entries,
    End,
}

impl Hasher {
    #[inline]
    fn mark(&mut self, mark: Mark) {
        self.byte(mark as u8);
    }

    fn variant(&mut self, index: u32) {
        self.mark(Mark::Variant);
        self.eight(index.into());
    }
}

macro_rules! numbers {
    ($($name:ident: $type:ty => $mark:ident as $wide:ty,)*) => {
        $(#[inline]
        fn $name(self, value: $type) -> Result<(), fmt::Error> {
            self.mark(Mark::$mark);
            self.eight(<$wide>::from(value) as u64);
            Ok(())
        })*
    };
}

impl Serializer for &mut Hasher {
    type Ok = ();
    type Error = fmt::Error;
    type SerializeSeq = Self;
    type SerializeTuple = Self;
    type SerializeTupleStruct = Self;
    type SerializeTupleVariant = Self;
    type SerializeMap = Self;
    type SerializeStruct = Self;
    type SerializeStructVariant = Self;

    numbers! {
        serialize_u8: u8 => Unsigned as u64,
        serialize_u16: u16 => Unsigned as u64,
        serialize_u32: u32 => Unsigned as u64,
        serialize_u64: u64 => Unsigned as u64,
        serialize_i8: i8 => Signed as i64,
        serialize_i16: i16 => Signed as i64,
        serialize_i32: i32 => Signed as i64,
        serialize_i64: i64 => Signed as i64,
        serialize_char: char => Char as u32,
    }

    #[inline]
    fn serialize_bool(self, value: bool) -> Result<(), fmt::Error> {
        self.mark(if value { Mark::True } else { Mark::False });
        Ok(())
    }

    fn serialize_f32(self, value: f32) -> Result<(), fmt::Error> {
        self.serialize_f64(value.into())
    }

    #[inline]
    fn serialize_f64(self, value: f64) -> Result<(), fmt::Error> {
        self.mark(Mark::Float);
        self.eight(value.to_bits());
        Ok(())
    }

    fn serialize_str(self, value: &str) -> Result<(), fmt::Error> {
        self.mark(Mark::Text);
        self.all(value.as_bytes());
        Ok(())
    }

    fn serialize_bytes(self, value: &[u8]) -> Result<(), fmt::Error> {
        self.mark(Mark::Bytes);
        self.all(value);
        Ok(())
    }

    fn serialize_none(self) -> Result<(), fmt::Error> {
        self.mark(Mark::Nothing);
        Ok(())
    }

    fn serialize_some<T: Serialize + ?Sized>(self, value: &T) -> Result<(), fmt::Error> {
        self.mark(Mark::Something);
        value.serialize(self)
    }

    fn serialize_unit(self) -> Result<(), fmt::Error> {
        self.mark(Mark::Unit);
        Ok(())
    }

    fn serialize_unit_struct(self, _: &'static str) -> Result<(), fmt::Error> {
        self.serialize_unit()
    }

    fn serialize_unit_variant(
        self,
        _: &'static str,
        index: u32,
        _: &'static str,
    ) -> Result<(), fmt::Error> {
        self.variant(index);
        Ok(())
    }

    fn serialize_newtype_struct<T: Serialize + ?Sized>(
        self,
        _: &'static str,
        value: &T,
    ) -> Result<(), fmt::Error> {
        value.serialize(self)
    }

    #[inline]
    fn serialize_newtype_variant<T: Serialize + ?Sized>(
        self,
        _: &'static str,
        index: u32,
        _: &'static str,
        value: &T,
    ) -> Result<(), fmt::Error> {
        self.variant(index);
        value.serialize(self)
    }

    fn serialize_seq(self, _: Option<usize>) -> Result<Self, fmt::Error> {
        self.mark(Mark::List);
        Ok(self)
    }

    fn serialize_tuple(self, _: usize) -> Result<Self, fmt::Error> {
        self.mark(Mark::List);
        Ok(self)
    }

    fn serialize_tuple_struct(self, _: &'static str, _: usize) -> Result<Self, fmt::Error> {
        self.mark(Mark::List);
        Ok(self)
    }

    fn serialize_tuple_variant(
        self,
        _: &'static str,
        index: u32,
        _: &'static str,
        _: usize,
    ) -> Result<Self, fmt::Error> {
        self.variant(index);
        self.mark(Mark::List);
        Ok(self)
    }

    fn serialize_map(self, _: Option<usize>) -> Result<Self, fmt::Error> {
        self.mark(Mark::Entries);
        Ok(self)
    }

    fn serialize_struct(self, _: &'static str, _: usize) -> Result<Self, fmt::Error> {
        self.mark(Mark::Fields);
        Ok(self)
    }

    fn serialize_struct_variant(
        self,
        _: &'static str,
        index: u32,
        _: &'static str,
        _: usize,
    ) -> Result<Self, fmt::Error> {
        self.variant(index);
        self.mark(Mark::Fields);
        Ok(self)
    }
}

macro_rules! lists {
    ($($trait:ident $method:ident,)*) => {
        $(impl ser::$trait for &mut Hasher {
            type Ok = ();
            type Error = fmt::Error;

            #[inline]
            fn $method<T: Serialize + ?Sized>(&mut self, value: &T) -> Result<(), fmt::Error> {
                value.serialize(&mut **self)
            }

            fn end(self) -> Result<(), fmt::Error> {
                self.mark(Mark::End);
                Ok(())
            }
        })*
    };
}

lists! {
    SerializeSeq serialize_element,
    SerializeTuple serialize_element,
    SerializeTupleStruct serialize_field,
    SerializeTupleVariant serialize_field,
}

macro_rules! named {
    ($($trait:ident,)*) => {
        $(impl ser::$trait for &mut Hasher {
            type Ok = ();
            type Error = fmt::Error;

            // With the name of the field: some are left out when they are empty.
            fn serialize_field<T: Serialize + ?Sized>(
                &mut self,
                name: &'static str,
                value: &T,
            ) -> Result<(), fmt::Error> {
                name.serialize(&mut **self)?;
                value.serialize(&mut **self)
            }

            fn end(self) -> Result<(), fmt::Error> {
                self.mark(Mark::End);
                Ok(())
            }
        })*
    };
}

named! { SerializeStruct, SerializeStructVariant, }

impl ser::SerializeMap for &mut Hasher {
    type Ok = ();
    type Error = fmt::Error;

    fn serialize_key<T: Serialize + ?Sized>(&mut self, key: &T) -> Result<(), fmt::Error> {
        key.serialize(&mut **self)
    }

    fn serialize_value<T: Serialize + ?Sized>(&mut self, value: &T) -> Result<(), fmt::Error> {
        value.serialize(&mut **self)
    }

    fn end(self) -> Result<(), fmt::Error> {
        self.mark(Mark::End);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};

    use serde::Serialize;

    use super::*;

    #[derive(Serialize, Default, Clone)]
    struct Sample {
        #[serde(skip_serializing_if = "Option::is_none")]
        a: Option<f64>,
        #[serde(skip_serializing_if = "Option::is_none")]
        b: Option<f64>,
        texts: Vec<String>,
        flags: Vec<bool>,
        numbers: Vec<f64>,
    }

    fn name(value: &impl Serialize) -> String {
        digest(value).unwrap().to_string()
    }

    #[test]
    fn different_values_have_different_names() {
        let mut names = BTreeSet::new();
        let mut count = 0;
        let mut add = |name: String| {
            count += 1;
            names.insert(name);
            assert_eq!(names.len(), count, "two values share a name");
        };
        let base = Sample::default();
        add(name(&base));
        for i in 1..200_u32 {
            let numbers = (0..i).map(f64::from).collect();
            add(name(&Sample {
                numbers,
                ..base.clone()
            }));
            let flags = vec![false; i as usize];
            add(name(&Sample {
                flags,
                ..base.clone()
            }));
        }
        for at in 0..200 {
            let mut flags = vec![false; 200];
            flags[at] = true;
            add(name(&Sample {
                flags,
                ..base.clone()
            }));
            let mut numbers = vec![1.0; 200];
            numbers[at] = 1.0_f64.next_up();
            add(name(&Sample {
                numbers,
                ..base.clone()
            }));
        }
        let texts = |list: &[&str]| Sample {
            texts: list.iter().map(ToString::to_string).collect(),
            ..base.clone()
        };
        for list in [
            &["ab", "c"][..],
            &["a", "bc"],
            &["abc"],
            &["", "abc"],
            &["abc", ""],
        ] {
            add(name(&texts(list)));
        }
        // A field that is left out must not pass for another one.
        add(name(&Sample {
            a: Some(0.0),
            ..base.clone()
        }));
        add(name(&Sample {
            b: Some(0.0),
            ..base.clone()
        }));
        add(name(&Sample {
            b: Some(-0.0),
            ..base.clone()
        }));
    }

    #[test]
    fn every_bit_of_a_number_counts() {
        let quiet = f64::NAN.to_bits();
        let numbers = [
            0,
            1,
            1 << 63,
            quiet,
            quiet | 1,
            quiet | 1 << 63,
            quiet | 1 << 50,
        ];
        let names: BTreeSet<_> = (numbers.iter())
            .map(|&bits| name(&vec![f64::from_bits(bits); 3]))
            .collect();
        assert_eq!(names.len(), numbers.len());
        let again = f64::from_bits(quiet | 1);
        assert_eq!(name(&again), name(&f64::from_bits(quiet | 1)));
    }

    #[test]
    fn empty_lists_have_their_places() {
        let lists: [&[&[&[u8]]]; 9] = [
            &[],
            &[&[]],
            &[&[], &[]],
            &[&[&[]]],
            &[&[&[]], &[]],
            &[&[], &[&[]]],
            &[&[&[], &[]]],
            &[&[&[]], &[&[]]],
            &[&[], &[], &[]],
        ];
        let names: BTreeSet<_> = lists.iter().map(name).collect();
        assert_eq!(names.len(), lists.len());
    }

    #[test]
    fn equal_values_have_equal_names() {
        let map: BTreeMap<String, Vec<f64>> = (0..50)
            .map(|i| (format!("key {i}"), vec![f64::from(i); 7]))
            .collect();
        assert_eq!(digest(&map), digest(&map.clone()));
        assert!(digest(&map).unwrap().bytes > 50 * 7 * 8);
    }

    #[test]
    fn the_kind_of_a_value_counts() {
        let names = [
            name(&1_u8),
            name(&1_i8),
            name(&1.0_f64),
            name(&'\u{1}'),
            name(&true),
            name(&Some(1_u8)),
            name(&vec![1_u8]),
            name(&vec![vec![1_u8]]),
            name(&(1_u8, vec![(); 0])),
            name(&"1"),
            name(&()),
            name(&None::<u8>),
        ];
        assert_eq!(names.iter().collect::<BTreeSet<_>>().len(), names.len());
    }
}
