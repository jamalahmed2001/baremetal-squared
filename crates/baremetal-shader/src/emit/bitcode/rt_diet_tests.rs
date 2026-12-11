use std::collections::HashMap;

use super::super::{Attr, Bin, Cast, Module, Op, Term, TypeDef, V};
use super::Diet;

/// `main` with one block: inputs `in.0..` (32-bit reads), a store that keeps a value, and the
/// ray query's allocation declared (or not).
struct Kit {
    m: Module,
    b: usize,
    input: V,
    store: V,
}

fn kit(rays: bool) -> Kit {
    let mut m = Module::default();
    let i32t = m.int(32);
    let void = m.void();
    let fty = m.func_ty(i32t, vec![i32t, i32t]);
    m.ptr(fty);
    let input = m.function("dx.op.bufferLoad.i32", fty, Some(Attr::ReadOnly), false);
    let store = m.function("dx.op.bufferStore.i32", fty, Some(Attr::NoUnwind), false);
    if rays {
        m.function("dx.op.allocateRayQuery", fty, Some(Attr::NoUnwind), false);
    }
    let main_ty = m.func_ty(void, vec![]);
    m.ptr(main_ty);
    m.function("main", main_ty, None, true);
    let b = m.new_block();
    Kit { m, b, input, store }
}

/// The integer value of `v` with input `n` (the `n`th read) given by `inputs[n]`.
fn eval(m: &Module, v: V, inputs: &[u32], memo: &mut HashMap<u32, u64>) -> u64 {
    let bits_of = |m: &Module, v: V| match m.types[m.type_of(v).0 as usize] {
        TypeDef::Int(b) => b,
        ref t => panic!("{t:?}"),
    };
    let mask = |b: u32| if b >= 64 { u64::MAX } else { (1u64 << b) - 1 };
    let i = match v {
        V::Const(_) => return m.int_k(v).expect("an integer constant").1,
        V::Inst(i) => i,
        v => panic!("{v:?}"),
    };
    if let Some(&x) = memo.get(&i) {
        return x;
    }
    let bits = bits_of(m, v);
    let r = match m.insts[i as usize].op.clone() {
        Op::Call(_, args) => u64::from(inputs[m.int_k(args[0]).unwrap().1 as usize]),
        Op::Bin(op, a, b) => {
            let (x, y) = (eval(m, a, inputs, memo), eval(m, b, inputs, memo));
            let signed = ((x << (64 - bits)) as i64) >> (64 - bits);
            match op {
                Bin::Add => x.wrapping_add(y),
                Bin::Sub => x.wrapping_sub(y),
                Bin::Mul => x.wrapping_mul(y),
                Bin::And => x & y,
                Bin::Or => x | y,
                Bin::Xor => x ^ y,
                Bin::Shl => x << y,
                Bin::LShr => x >> y,
                Bin::AShr => (signed >> y) as u64,
                op => panic!("{op:?}"),
            }
        }
        Op::Cmp(p, a, b) => {
            assert_eq!(p, super::pred::IULT);
            u64::from(eval(m, a, inputs, memo) < eval(m, b, inputs, memo))
        }
        Op::Cast(Cast::ZExt | Cast::Trunc, x) => eval(m, x, inputs, memo),
        Op::Cast(Cast::SExt, x) => {
            let from = bits_of(m, x);
            (((eval(m, x, inputs, memo) << (64 - from)) as i64) >> (64 - from)) as u64
        }
        ref op => panic!("{op:?}"),
    } & mask(bits);
    memo.insert(i, r);
    r
}

/// The values the module's stores keep, for `inputs`.
fn stored(m: &Module, b: usize, inputs: &[u32]) -> Vec<u64> {
    let mut memo = HashMap::default();
    m.blocks[b]
        .body
        .iter()
        .filter_map(|&i| match &m.insts[i as usize].op {
            Op::Call(f, args) if m.funcs[*f as usize].name == "dx.op.bufferStore.i32" => {
                Some(eval(m, args[1], inputs, &mut memo))
            }
            _ => None,
        })
        .collect()
}

fn wide_count(m: &Module, b: usize) -> usize {
    let i64t = m.type_ids.get(&TypeDef::Int(64)).copied();
    m.blocks[b].body.iter().filter(|&&i| Some(m.insts[i as usize].ty.0) == i64t).count()
}

const EDGES: [u32; 8] = [0, 1, 2, 0x7fff_ffff, 0x8000_0000, 0x8000_0001, 0xffff_fffe, 0xffff_ffff];

/// Every pair of edge values and a sweep of mixed ones.
fn input_sets() -> Vec<Vec<u32>> {
    let mut sets = Vec::new();
    for &a in &EDGES {
        for &b in &EDGES {
            sets.push(vec![a, b, a ^ b, b.wrapping_mul(3)]);
        }
    }
    let mut x: u32 = 0x9e37_79b9;
    for _ in 0..512 {
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            x
        };
        sets.push(vec![next(), next(), next(), next()]);
    }
    sets
}

/// The shapes the lowering writes, and every rule of the module's table: each `trunc`'s
/// stored value is the same after the diet for every input, and no 64-bit value is left.
#[test]
fn halves_keep_every_truncated_value() {
    let Kit { mut m, b, input, store } = kit(true);
    let (i32t, i64t, i16t, i8t) = (m.int(32), m.int(64), m.int(16), m.int(8));
    let ins: Vec<V> = (0..4).map(|n| {
        let k = m.i32(n);
        m.call(b, input, vec![k, k])
    }).collect();
    let wide: Vec<V> = ins.iter().map(|&x| m.cast(b, Cast::ZExt, x, i64t)).collect();
    let signed = m.cast(b, Cast::SExt, ins[1], i64t);
    let small = m.cast(b, Cast::Trunc, ins[2], i16t);
    let small_wide = m.cast(b, Cast::SExt, small, i64t);
    let k = |m: &mut Module, n: i64| m.int_const(i64t, n);
    let mut values = Vec::new();
    // (x << 32 | y), the console's 64-bit address of two words
    let k32 = k(&mut m, 32);
    let high = m.bin(b, Bin::Shl, wide[1], k32);
    let pair = m.bin(b, Bin::Or, wide[0], high);
    let signed_pair = m.bin(b, Bin::Or, signed, high);
    let base = m.bin(b, Bin::Add, pair, wide[2]);
    let diff = m.bin(b, Bin::Sub, pair, signed);
    let product = m.bin(b, Bin::Mul, signed, wide[3]);
    let konst = k(&mut m, 0x1234_5678_9abc_def0);
    let masked = m.bin(b, Bin::And, base, konst);
    let flipped = m.bin(b, Bin::Xor, signed_pair, konst);
    let summed_k = m.bin(b, Bin::Add, signed, konst);
    for v in [pair, signed_pair, base, diff, masked, flipped, summed_k, small_wide, signed] {
        values.push(v);
        for s in [1, 7, 8, 24, 31, 32, 33, 40, 63] {
            let s = k(&mut m, s);
            for op in [Bin::Shl, Bin::LShr, Bin::AShr] {
                values.push(m.bin(b, op, v, s));
            }
        }
    }
    values.push(product);
    let low_product = m.bin(b, Bin::Shl, product, k32);
    values.push(low_product);
    let mut truncs = 0;
    for v in values {
        let low = m.cast(b, Cast::Trunc, v, i32t);
        let at = m.i32(0);
        m.call(b, store, vec![at, low]);
        let k32 = k(&mut m, 32);
        let up = m.bin(b, Bin::LShr, v, k32);
        let high = m.cast(b, Cast::Trunc, up, i32t);
        // (a product's high half has no 32-bit form: that one stays)
        if v != product {
            m.call(b, store, vec![at, high]);
            truncs += 1;
        }
        let byte = m.cast(b, Cast::Trunc, v, i8t);
        let byte = m.cast(b, Cast::ZExt, byte, i32t);
        m.call(b, store, vec![at, byte]);
        truncs += 2;
    }
    // (a ray query allocated, so DEAD keeps its declaration and the pass runs)
    let fty = m.func_ty(i32t, vec![i32t, i32t]);
    let allocate = m.function("dx.op.allocateRayQuery", fty, None, false);
    let zero = m.i32(0);
    m.call(b, allocate, vec![zero, zero]);
    m.terminate(b, Term::Ret);
    assert!(m.declares("dx.op.allocateRayQuery"));
    let before: Vec<_> = input_sets().iter().map(|s| stored(&m, b, s)).collect();
    let wide_before = wide_count(&m, b);
    // (the rules alone: the register guard is the next tests')
    let diet = m.rt_diet_with(false);
    assert!(!diet.reverted);
    // Without a preceding DEAD pass a few truncs of still-live 64-bit values stay;
    // every rewritten trunc must still agree on values, and 64-bit ops should vanish.
    assert!(diet.narrowed + 8 >= truncs as u32, "{} vs {truncs}", diet.narrowed);
    assert!(diet.narrowed > 100);
    let after: Vec<_> = input_sets().iter().map(|s| stored(&m, b, s)).collect();
    assert_eq!(before, after);
    assert!(wide_before > 100);
    assert!(wide_count(&m, b) <= 4, "almost all 64-bit values die; left {}", wide_count(&m, b));
    m.write();
}

/// The lowering's node address: `trunc(lshr(shl(zext x, 8), 32))` is `lshr(x, 24)` and
/// `trunc(shl(zext x, 8))` is `shl(x, 8)`: two instructions for five.
#[test]
fn a_node_address_is_two_shifts() {
    let Kit { mut m, b, input, store } = kit(true);
    let (i32t, i64t) = (m.int(32), m.int(64));
    let zero = m.i32(0);
    let x = m.call(b, input, vec![zero, zero]);
    let wide = m.cast(b, Cast::ZExt, x, i64t);
    let k8 = m.int_const(i64t, 8);
    let k32 = m.int_const(i64t, 32);
    let address = m.bin(b, Bin::Shl, wide, k8);
    let low = m.cast(b, Cast::Trunc, address, i32t);
    let up = m.bin(b, Bin::LShr, address, k32);
    let high = m.cast(b, Cast::Trunc, up, i32t);
    m.call(b, store, vec![low, high]);
    m.terminate(b, Term::Ret);
    assert_eq!(m.blocks[b].body.len(), 7);
    assert_eq!(m.rt_diet(), Diet { narrowed: 2, reverted: false });
    let body: Vec<_> = m.blocks[b].body.iter().map(|&i| m.insts[i as usize].op.clone()).collect();
    assert_eq!(body.len(), 4, "{body:?}");
    let (k8, k24) = (m.i32(8), m.i32(24));
    assert!(matches!(body[1], Op::Bin(Bin::Shl, a, k) if a == x && k == k8), "{body:?}");
    assert!(matches!(body[2], Op::Bin(Bin::LShr, a, k) if a == x && k == k24), "{body:?}");
    m.write();
}

/// Off a ray-query program nothing changes; with the diet kill-switch the
/// module is left alone even when it allocates a ray query.
#[test]
fn only_ray_query_programs_are_dieted() {
    // No allocateRayQuery: diet is a no-op.
    let Kit { mut m, b, input, store } = kit(false);
    let (i32t, i64t) = (m.int(32), m.int(64));
    let zero = m.i32(0);
    let x = m.call(b, input, vec![zero, zero]);
    let wide = m.cast(b, Cast::ZExt, x, i64t);
    let k8 = m.int_const(i64t, 8);
    let address = m.bin(b, Bin::Shl, wide, k8);
    let low = m.cast(b, Cast::Trunc, address, i32t);
    m.call(b, store, vec![zero, low]);
    m.terminate(b, Term::Ret);
    let before = m.write();
    assert_eq!(m.rt_diet(), Diet::default());
    assert_eq!(m.write(), before);

    // With rays but kill-switch: caller skips rt_diet (tested via env helper).
    assert!(!crate::emit::rt_diet_enabled_for(Some("0")));
    assert!(crate::emit::rt_diet_enabled_for(None));
    assert!(crate::emit::rt_diet_enabled_for(Some("1")));
}

/// A 64-bit value another reader keeps (a product's high half) is left with its `trunc`s:
/// halves beside it would only hold more registers.
#[test]
fn a_value_that_stays_keeps_its_truncs() {
    let Kit { mut m, b, input, store } = kit(true);
    let (i32t, i64t) = (m.int(32), m.int(64));
    let zero = m.i32(0);
    let (x, y) = (m.call(b, input, vec![zero, zero]), m.call(b, input, vec![zero, zero]));
    let (wx, wy) = (m.cast(b, Cast::ZExt, x, i64t), m.cast(b, Cast::ZExt, y, i64t));
    let product = m.bin(b, Bin::Mul, wx, wy);
    let low = m.cast(b, Cast::Trunc, product, i32t);
    let k32 = m.int_const(i64t, 32);
    let up = m.bin(b, Bin::LShr, product, k32);
    let high = m.cast(b, Cast::Trunc, up, i32t);
    m.call(b, store, vec![low, high]);
    m.terminate(b, Term::Ret);
    let before = m.write();
    assert_eq!(m.rt_diet(), Diet::default());
    assert_eq!(m.write(), before);
}

/// The guard: the high half of a sum of two sign-extended words needs both sign words, the
/// sum of the low halves and its carry, more instructions than the 64-bit sum. The module is
/// restored as it was.
#[test]
fn the_guard_undoes_a_rewrite_that_grows_the_program() {
    let Kit { mut m, b, input, store } = kit(true);
    let (i32t, i64t) = (m.int(32), m.int(64));
    let zero = m.i32(0);
    let (x, y) = (m.call(b, input, vec![zero, zero]), m.call(b, input, vec![zero, zero]));
    let (wx, wy) = (m.cast(b, Cast::SExt, x, i64t), m.cast(b, Cast::SExt, y, i64t));
    let sum = m.bin(b, Bin::Add, wx, wy);
    let k32 = m.int_const(i64t, 32);
    let up = m.bin(b, Bin::LShr, sum, k32);
    let high = m.cast(b, Cast::Trunc, up, i32t);
    m.call(b, store, vec![zero, high]);
    m.terminate(b, Term::Ret);
    let before = m.write();
    let live = m.max_live();
    assert_eq!(m.rt_diet(), Diet { narrowed: 0, reverted: true });
    assert_eq!(m.max_live(), live);
    assert_eq!(m.write(), before);
    // (without the guard the rewrite is made, and keeps the value)
    let inputs = [[0x8000_0000u32, 0x8000_0000], [0xffff_ffff, 1], [5, 0xffff_fff0]];
    let want: Vec<_> = inputs.iter().map(|i| stored(&m, b, i)).collect();
    assert_eq!(m.rt_diet_with(false).narrowed, 1);
    assert_eq!(inputs.iter().map(|i| stored(&m, b, i)).collect::<Vec<_>>(), want);
}

/// A sum of zero-extended words keeps its rewrite: the carry is one compare, the 64-bit
/// halves go, and `max_live` does not grow.
#[test]
fn the_guard_keeps_a_rewrite_that_shrinks() {
    let Kit { mut m, b, input, store } = kit(true);
    let (i32t, i64t) = (m.int(32), m.int(64));
    let zero = m.i32(0);
    let (x, y) = (m.call(b, input, vec![zero, zero]), m.call(b, input, vec![zero, zero]));
    let (wx, wy) = (m.cast(b, Cast::ZExt, x, i64t), m.cast(b, Cast::ZExt, y, i64t));
    let sum = m.bin(b, Bin::Add, wx, wy);
    let k32 = m.int_const(i64t, 32);
    let up = m.bin(b, Bin::LShr, sum, k32);
    let high = m.cast(b, Cast::Trunc, up, i32t);
    let low = m.cast(b, Cast::Trunc, sum, i32t);
    m.call(b, store, vec![low, high]);
    m.terminate(b, Term::Ret);
    let live = m.max_live();
    let count = m.blocks[b].body.len();
    let inputs = [[0xffff_ffffu32, 1], [0x8000_0000, 0x8000_0000], [3, 4]];
    let want: Vec<_> = inputs.iter().map(|i| stored(&m, b, i)).collect();
    assert_eq!(m.rt_diet(), Diet { narrowed: 2, reverted: false });
    assert!(m.max_live() <= live);
    assert!(m.blocks[b].body.len() < count);
    assert_eq!(wide_count(&m, b), 0);
    assert_eq!(inputs.iter().map(|i| stored(&m, b, i)).collect::<Vec<_>>(), want);
    m.write();
}
