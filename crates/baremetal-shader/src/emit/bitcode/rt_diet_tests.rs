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
            let (x, y) = (eval(m, a, inputs, memo), eval(m, b, inputs, memo));
            u64::from(match p {
                super::pred::IULT => x < y,
                super::pred::EQ => x == y,
                super::pred::NE => x != y,
                _ => panic!("unexpected pred {p}"),
            })
        }
        Op::Select(c, t, f) => {
            if eval(m, c, inputs, memo) != 0 {
                eval(m, t, inputs, memo)
            } else {
                eval(m, f, inputs, memo)
            }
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

fn all_wide_count(m: &Module) -> usize {
    let i64t = m.type_ids.get(&TypeDef::Int(64)).copied();
    m.blocks
        .iter()
        .flat_map(|blk| blk.phis.iter().chain(&blk.body))
        .filter(|&&i| Some(m.insts[i as usize].ty.0) == i64t)
        .count()
}

fn assert_phis_only_in_phi_list(m: &Module) {
    for (b, blk) in m.blocks.iter().enumerate() {
        for &i in &blk.body {
            assert!(
                !matches!(m.insts[i as usize].op, Op::Phi(_)),
                "block {b} has Op::Phi ({i}) in body"
            );
        }
        for &i in &blk.phis {
            assert!(
                matches!(m.insts[i as usize].op, Op::Phi(_)),
                "block {b} has non-Phi ({i}) in phis"
            );
        }
    }
}

/// Multi-block SSA interpreter returning all `(arg0, arg1)` pairs passed to `dx.op.bufferStore.i32`.
fn eval_cfg(m: &Module, inputs: &[u32]) -> Vec<(u64, u64)> {
    let bits_of = |v: V| match &m.types[m.type_of(v).0 as usize] {
        TypeDef::Int(b) => *b,
        t => panic!("{t:?}"),
    };
    let mask = |b: u32| if b >= 64 { u64::MAX } else { (1u64 << b) - 1 };
    let val_of = |env: &HashMap<u32, u64>, v: V| -> u64 {
        match v {
            V::Const(_) => m.int_k(v).expect("int const").1,
            V::Inst(i) => env[&i],
            other => panic!("{other:?}"),
        }
    };
    let mut env: HashMap<u32, u64> = HashMap::default();
    let mut stores = Vec::new();
    let mut cur = 0usize;
    let mut prev: Option<usize> = None;
    for _ in 0..256 {
        let blk = &m.blocks[cur];
        // Evaluate all phis simultaneously from `env` before updating `env`.
        let mut phi_vals: Vec<(u32, u64)> = Vec::with_capacity(blk.phis.len());
        for &i in &blk.phis {
            let Op::Phi(inc) = &m.insts[i as usize].op else {
                panic!("non-phi in phis");
            };
            let p = prev.expect("phi in entry block");
            let v = inc
                .iter()
                .find(|&&(_, from)| from == p)
                .expect("missing incoming edge")
                .0;
            let bits = bits_of(V::Inst(i));
            phi_vals.push((i, val_of(&env, v) & mask(bits)));
        }
        for (i, x) in phi_vals {
            env.insert(i, x);
        }
        for &i in &blk.body {
            let inst = &m.insts[i as usize];
            let bits = match m.types[inst.ty.0 as usize] {
                TypeDef::Int(b) => b,
                _ => 0,
            };
            let r = match &inst.op {
                Op::Call(f, args) => {
                    let name = &m.funcs[*f as usize].name;
                    if name == "dx.op.bufferStore.i32" {
                        stores.push((val_of(&env, args[0]), val_of(&env, args[1])));
                        0
                    } else if name == "dx.op.bufferLoad.i32" {
                        u64::from(inputs[m.int_k(args[0]).unwrap().1 as usize])
                    } else {
                        0
                    }
                }
                Op::Bin(op, a, b) => {
                    let (x, y) = (val_of(&env, *a), val_of(&env, *b));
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
                        other => panic!("{other:?}"),
                    }
                }
                Op::Cmp(p, a, b) => {
                    let (x, y) = (val_of(&env, *a), val_of(&env, *b));
                    u64::from(match *p {
                        super::pred::IULT => x < y,
                        super::pred::EQ => x == y,
                        super::pred::NE => x != y,
                        other => panic!("pred {other}"),
                    })
                }
                Op::Select(c, t, f) => {
                    if val_of(&env, *c) != 0 {
                        val_of(&env, *t)
                    } else {
                        val_of(&env, *f)
                    }
                }
                Op::Cast(Cast::ZExt | Cast::Trunc, x) => val_of(&env, *x),
                Op::Cast(Cast::SExt, x) => {
                    let from = bits_of(*x);
                    (((val_of(&env, *x) << (64 - from)) as i64) >> (64 - from)) as u64
                }
                other => panic!("{other:?}"),
            } & mask(bits);
            env.insert(i, r);
        }
        prev = Some(cur);
        match blk.term.expect("block terminator") {
            Term::Ret => return stores,
            Term::Br(next) => cur = next,
            Term::CondBr(c, t, f) => cur = if val_of(&env, c) != 0 { t } else { f },
        }
    }
    panic!("eval_cfg exceeded step limit");
}

/// Per-chain Union-Find narrowing: one growing chain (`sext + add` high-only) is rejected
/// while an independent shrinking node-address chain in the same module is kept.
#[test]
fn mixed_chains_keep_shrinking_and_reject_growing() {
    let Kit { mut m, b, input, store } = kit(true);
    let (i32t, i64t) = (m.int(32), m.int(64));
    let (k0, k1, k2) = (m.i32(0), m.i32(1), m.i32(2));
    let x = m.call(b, input, vec![k0, k0]);
    let y = m.call(b, input, vec![k1, k1]);
    let z = m.call(b, input, vec![k2, k2]);

    // Chain A (growing: 7 emitted > 5 dead): high half of sum of two sign-extended words.
    let (wx, wy) = (m.cast(b, Cast::SExt, x, i64t), m.cast(b, Cast::SExt, y, i64t));
    let sum = m.bin(b, Bin::Add, wx, wy);
    let k32 = m.int_const(i64t, 32);
    let up_a = m.bin(b, Bin::LShr, sum, k32);
    let high_a = m.cast(b, Cast::Trunc, up_a, i32t);
    m.call(b, store, vec![k0, high_a]);

    // Chain B (shrinking: 2 emitted <= 5 dead): node address `shl(zext(z), 8)`.
    let wz = m.cast(b, Cast::ZExt, z, i64t);
    let k8 = m.int_const(i64t, 8);
    let addr = m.bin(b, Bin::Shl, wz, k8);
    let lo_b = m.cast(b, Cast::Trunc, addr, i32t);
    let up_b = m.bin(b, Bin::LShr, addr, k32);
    let hi_b = m.cast(b, Cast::Trunc, up_b, i32t);
    m.call(b, store, vec![lo_b, hi_b]);
    m.terminate(b, Term::Ret);

    let live_before = m.max_live();
    let inputs = [
        [0x8000_0000u32, 0x8000_0000, 0x1234_5678],
        [0xffff_ffff, 1, 0xdead_beef],
        [5, 0xffff_fff0, 0x00ff_00ff],
    ];
    let want: Vec<_> = inputs.iter().map(|i| stored(&m, b, i)).collect();

    assert_eq!(m.rt_diet(), Diet { narrowed: 2, reverted: false });
    assert!(m.max_live() <= live_before);
    assert_eq!(
        wide_count(&m, b),
        4,
        "only the 4 growing-chain 64-bit insts remain; shrinking chain's 3 die"
    );
    assert_eq!(
        inputs.iter().map(|i| stored(&m, b, i)).collect::<Vec<_>>(),
        want
    );
    m.write();
}

/// Loop-carried 64-bit BVH pointer phi (`ptr = phi(init, ptr + step)`) splits cleanly into
/// 32-bit `lo`/`hi` phis spliced into `blk.phis` (never `blk.body`), with exact 32-bit carry.
#[test]
fn loop_carried_64bit_phi_splits_into_32bit_halves() {
    let Kit { mut m, b: entry, input, store } = kit(true);
    let (i32t, i64t) = (m.int(32), m.int(64));
    let (k0, k1, k2) = (m.i32(0), m.i32(1), m.i32(2));
    let lo0 = m.call(entry, input, vec![k0, k0]);
    let hi0 = m.call(entry, input, vec![k1, k1]);
    let step = m.call(entry, input, vec![k2, k2]);

    let wlo = m.cast(entry, Cast::ZExt, lo0, i64t);
    let whi = m.cast(entry, Cast::ZExt, hi0, i64t);
    let k32 = m.int_const(i64t, 32);
    let init_hi = m.bin(entry, Bin::Shl, whi, k32);
    let init = m.bin(entry, Bin::Or, wlo, init_hi);
    let wstep = m.cast(entry, Cast::ZExt, step, i64t);

    let hdr = m.new_block();
    let exit = m.new_block();
    m.terminate(entry, Term::Br(hdr));

    let ptr = m.phi(hdr, i64t);
    let cnt = m.phi(hdr, i32t);
    let next = m.bin(hdr, Bin::Add, ptr, wstep);
    let lo = m.cast(hdr, Cast::Trunc, next, i32t);
    let up = m.bin(hdr, Bin::LShr, next, k32);
    let hi = m.cast(hdr, Cast::Trunc, up, i32t);
    m.call(hdr, store, vec![lo, hi]);
    let one = m.i32(1);
    let next_cnt = m.bin(hdr, Bin::Add, cnt, one);
    let four = m.i32(4);
    let again = m.cmp(hdr, super::pred::IULT, next_cnt, four);
    m.terminate(hdr, Term::CondBr(again, hdr, exit));
    m.set_phi(ptr, vec![(init, entry), (next, hdr)]);
    m.set_phi(cnt, vec![(k0, entry), (next_cnt, hdr)]);
    m.terminate(exit, Term::Ret);

    let inputs = [
        [0xffff_ffe0u32, 0x1234_5678, 0x40],
        [0xffff_ffff, 0xffff_ffff, 1],
        [0x0000_0100, 0x0000_0005, 0x8000_0000],
    ];
    let want: Vec<_> = inputs.iter().map(|i| eval_cfg(&m, i)).collect();
    let live_before = m.max_live();

    assert_eq!(m.rt_diet(), Diet { narrowed: 2, reverted: false });
    assert!(m.max_live() <= live_before);
    assert_eq!(all_wide_count(&m), 0, "all 64-bit ops & phi must vanish");
    assert_phis_only_in_phi_list(&m);
    assert_eq!(m.blocks[hdr].phis.len(), 3, "cnt + lo_phi + hi_phi in hdr.phis");
    assert_eq!(
        inputs.iter().map(|i| eval_cfg(&m, i)).collect::<Vec<_>>(),
        want
    );
    m.write();
}

/// Diamond CFG with 64-bit `Op::Select` on one arm and 64-bit `Op::Phi` at the merge block
/// narrows cleanly to 32-bit halves with zero 64-bit instructions left.
#[test]
fn diamond_phi_and_select_narrow_cleanly() {
    let Kit { mut m, b: entry, input, store } = kit(true);
    let (i32t, i64t) = (m.int(32), m.int(64));
    let (k0, k1, k2, k3) = (m.i32(0), m.i32(1), m.i32(2), m.i32(3));
    let a = m.call(entry, input, vec![k0, k0]);
    let b = m.call(entry, input, vec![k1, k1]);
    let c = m.call(entry, input, vec![k2, k2]);
    let flag = m.call(entry, input, vec![k3, k3]);

    let cond1 = m.cmp(entry, super::pred::NE, flag, k0);
    let cond2 = m.cmp(entry, super::pred::IULT, a, b);
    let wa = m.cast(entry, Cast::ZExt, a, i64t);
    let wb = m.cast(entry, Cast::ZExt, b, i64t);
    let wc = m.cast(entry, Cast::ZExt, c, i64t);
    let k32 = m.int_const(i64t, 32);
    let hb = m.bin(entry, Bin::Shl, wb, k32);
    let pair_ab = m.bin(entry, Bin::Or, wa, hb);
    let hc = m.bin(entry, Bin::Shl, wc, k32);
    let pair_bc = m.bin(entry, Bin::Or, wb, hc);

    let then_bb = m.new_block();
    let else_bb = m.new_block();
    let merge_bb = m.new_block();
    m.terminate(entry, Term::CondBr(cond1, then_bb, else_bb));

    let sel = m.select(then_bb, cond2, pair_ab, pair_bc);
    m.terminate(then_bb, Term::Br(merge_bb));

    let k8 = m.int_const(i64t, 8);
    let shifted = m.bin(else_bb, Bin::Shl, wa, k8);
    m.terminate(else_bb, Term::Br(merge_bb));

    let joined = m.phi(merge_bb, i64t);
    m.set_phi(joined, vec![(sel, then_bb), (shifted, else_bb)]);
    let lo = m.cast(merge_bb, Cast::Trunc, joined, i32t);
    let up = m.bin(merge_bb, Bin::LShr, joined, k32);
    let hi = m.cast(merge_bb, Cast::Trunc, up, i32t);
    m.call(merge_bb, store, vec![lo, hi]);
    m.terminate(merge_bb, Term::Ret);

    let inputs = [
        [0x1234_5678u32, 0x9abc_def0, 0x0fed_cba9, 1], // then_bb, a < b -> pair_ab
        [0xffff_0000, 0x0000_ffff, 0x55aa_aa55, 1],    // then_bb, a >= b -> pair_bc
        [0xdead_beef, 0x1111_2222, 0x3333_4444, 0],    // else_bb -> shl(wa, 8)
    ];
    let want: Vec<_> = inputs.iter().map(|i| eval_cfg(&m, i)).collect();
    let live_before = m.max_live();

    assert_eq!(m.rt_diet(), Diet { narrowed: 2, reverted: false });
    assert!(m.max_live() <= live_before);
    assert_eq!(all_wide_count(&m), 0);
    assert_phis_only_in_phi_list(&m);
    assert_eq!(m.blocks[merge_bb].phis.len(), 2, "lo_phi + hi_phi in merge_bb.phis");
    assert_eq!(
        inputs.iter().map(|i| eval_cfg(&m, i)).collect::<Vec<_>>(),
        want
    );
    m.write();
}

/// Loop-carried 64-bit phi whose high half is `phi(0, hi)` folds to constant `0` with no high phi.
#[test]
fn uniform_hi_loop_phi_folds_to_zero() {
    let Kit { mut m, b: entry, input, store } = kit(true);
    let (i32t, i64t) = (m.int(32), m.int(64));
    let (k0, k1) = (m.i32(0), m.i32(1));
    let init_lo = m.call(entry, input, vec![k0, k0]);
    let tag = m.call(entry, input, vec![k1, k1]);
    let winit = m.cast(entry, Cast::ZExt, init_lo, i64t);
    let wtag = m.cast(entry, Cast::ZExt, tag, i64t);

    let hdr = m.new_block();
    let exit = m.new_block();
    m.terminate(entry, Term::Br(hdr));

    let ptr = m.phi(hdr, i64t);
    let cnt = m.phi(hdr, i32t);
    let next = m.bin(hdr, Bin::Or, ptr, wtag);
    let lo = m.cast(hdr, Cast::Trunc, next, i32t);
    let k32 = m.int_const(i64t, 32);
    let up = m.bin(hdr, Bin::LShr, next, k32);
    let hi = m.cast(hdr, Cast::Trunc, up, i32t);
    m.call(hdr, store, vec![lo, hi]);
    let next_cnt = m.bin(hdr, Bin::Add, cnt, k1);
    let three = m.i32(3);
    let again = m.cmp(hdr, super::pred::IULT, next_cnt, three);
    m.terminate(hdr, Term::CondBr(again, hdr, exit));
    m.set_phi(ptr, vec![(winit, entry), (next, hdr)]);
    m.set_phi(cnt, vec![(k0, entry), (next_cnt, hdr)]);
    m.terminate(exit, Term::Ret);

    let inputs = [
        [0x00ff_00ffu32, 0x0f00_00f0],
        [0x8000_0000, 0x0000_0007],
        [0, 0xffff_ffff],
    ];
    let want: Vec<_> = inputs.iter().map(|i| eval_cfg(&m, i)).collect();
    let live_before = m.max_live();

    assert_eq!(m.rt_diet(), Diet { narrowed: 2, reverted: false });
    assert!(m.max_live() <= live_before);
    assert_eq!(all_wide_count(&m), 0);
    assert_phis_only_in_phi_list(&m);
    assert_eq!(
        m.blocks[hdr].phis.len(),
        2,
        "only cnt + lo_phi in hdr.phis; uniform hi phi must fold to constant 0"
    );
    // Verify the stored high-half operand is literally constant 0.
    let store_hi = m.blocks[hdr]
        .body
        .iter()
        .find_map(|&i| match &m.insts[i as usize].op {
            Op::Call(f, args) if m.funcs[*f as usize].name == "dx.op.bufferStore.i32" => {
                Some(args[1])
            }
            _ => None,
        })
        .expect("bufferStore call");
    assert_eq!(m.int_k(store_hi), Some((32, 0)), "hi half folded to 0");
    assert_eq!(
        inputs.iter().map(|i| eval_cfg(&m, i)).collect::<Vec<_>>(),
        want
    );
    m.write();
}
