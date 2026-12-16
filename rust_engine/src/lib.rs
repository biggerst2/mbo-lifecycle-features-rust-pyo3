use numpy::ndarray::{Array1, Array2};
use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1};
use pyo3::prelude::*;
use std::collections::{BTreeMap, HashMap, VecDeque};

// ─── Constants ───────────────────────────────────────────────────────────
const ACT_ADD: u8 = 0;
const ACT_CANCEL: u8 = 1;
const ACT_MODIFY: u8 = 2;
const ACT_TRADE: u8 = 3;
const ACT_FILL: u8 = 4;
const ACT_RESET: u8 = 5;

const SIDE_BID: u8 = 0;
const SIDE_ASK: u8 = 1;

const TICK_SIZE: f64 = 0.25;
const NS_PER_SEC: i64 = 1_000_000_000;
const FLEETING_NS: i64 = 100_000_000; // 100ms

const N_FEATURES: usize = 30;

// ─── Order Book ──────────────────────────────────────────────────────────
struct OrderEntry {
    price: f64,
    size: i32,
    side: u8,
}

struct OrderBook {
    orders: HashMap<u64, OrderEntry>,
    bid_levels: BTreeMap<i64, i32>,
    ask_levels: BTreeMap<i64, i32>,
    best_bid: f64,
    best_bid_sz: i32,
    best_ask: f64,
    best_ask_sz: i32,
}

#[inline]
fn price_key(p: f64) -> i64 {
    (p * 10000.0) as i64
}

impl OrderBook {
    fn new() -> Self {
        OrderBook {
            orders: HashMap::with_capacity(50_000),
            bid_levels: BTreeMap::new(),
            ask_levels: BTreeMap::new(),
            best_bid: 0.0, best_bid_sz: 0,
            best_ask: 0.0, best_ask_sz: 0,
        }
    }

    fn reset(&mut self) {
        self.orders.clear();
        self.bid_levels.clear();
        self.ask_levels.clear();
        self.best_bid = 0.0; self.best_bid_sz = 0;
        self.best_ask = 0.0; self.best_ask_sz = 0;
    }

    fn refresh_bbo(&mut self) {
        if let Some((&pk, &sz)) = self.bid_levels.iter().next_back() {
            self.best_bid = pk as f64 / 10000.0;
            self.best_bid_sz = sz;
        } else {
            self.best_bid = 0.0; self.best_bid_sz = 0;
        }
        if let Some((&pk, &sz)) = self.ask_levels.iter().next() {
            self.best_ask = pk as f64 / 10000.0;
            self.best_ask_sz = sz;
        } else {
            self.best_ask = 0.0; self.best_ask_sz = 0;
        }
    }

    fn add_level(&mut self, price: f64, size: i32, side: u8) {
        let pk = price_key(price);
        let book = if side == SIDE_BID { &mut self.bid_levels } else { &mut self.ask_levels };
        *book.entry(pk).or_insert(0) += size;
        if side == SIDE_BID && price >= self.best_bid {
            self.best_bid = price;
            self.best_bid_sz = *self.bid_levels.get(&pk).unwrap_or(&0);
        } else if side == SIDE_ASK && (self.best_ask == 0.0 || price <= self.best_ask) {
            self.best_ask = price;
            self.best_ask_sz = *self.ask_levels.get(&pk).unwrap_or(&0);
        }
    }

    fn remove_level(&mut self, price: f64, size: i32, side: u8) {
        let pk = price_key(price);
        let book = if side == SIDE_BID { &mut self.bid_levels } else { &mut self.ask_levels };
        if let Some(v) = book.get_mut(&pk) {
            *v -= size;
            if *v <= 0 { book.remove(&pk); }
        }
        if (side == SIDE_BID && price >= self.best_bid) ||
           (side == SIDE_ASK && price <= self.best_ask) {
            self.refresh_bbo();
        }
    }

    fn process(&mut self, action: u8, side: u8, price: f64, size: i32, oid: u64) {
        match action {
            ACT_RESET => self.reset(),
            ACT_ADD => {
                self.orders.insert(oid, OrderEntry { price, size, side });
                self.add_level(price, size, side);
            }
            ACT_CANCEL => {
                if let Some(e) = self.orders.remove(&oid) {
                    self.remove_level(e.price, e.size, e.side);
                }
            }
            ACT_MODIFY => {
                if let Some(e) = self.orders.get(&oid) {
                    let (old_p, old_s, old_side) = (e.price, e.size, e.side);
                    self.remove_level(old_p, old_s, old_side);
                    self.orders.insert(oid, OrderEntry { price, size, side: old_side });
                    self.add_level(price, size, old_side);
                }
            }
            ACT_TRADE | ACT_FILL => {
                if let Some(e) = self.orders.get(&oid) {
                    let (old_p, old_s, old_side) = (e.price, e.size, e.side);
                    let remaining = old_s - size;
                    if remaining <= 0 {
                        self.orders.remove(&oid);
                        self.remove_level(old_p, old_s, old_side);
                    } else {
                        self.remove_level(old_p, size, old_side);
                        self.orders.insert(oid, OrderEntry { price: old_p, size: remaining, side: old_side });
                    }
                }
            }
            _ => {}
        }
    }

    fn top3_depth(&self) -> ([f64; 3], [f64; 3]) {
        let mut bid_d = [0.0f64; 3];
        let mut ask_d = [0.0f64; 3];
        for (i, (_, &sz)) in self.bid_levels.iter().rev().take(3).enumerate() {
            bid_d[i] = sz as f64;
        }
        for (i, (_, &sz)) in self.ask_levels.iter().take(3).enumerate() {
            ask_d[i] = sz as f64;
        }
        (bid_d, ask_d)
    }
}

// ─── Completed / Trade / Iceberg types ───────────────────────────────────
#[derive(Clone)]
struct CompletedOrder {
    side: u8,
    cancelled: bool,
    lifetime_ns: i64,
    original_size: i32,
    filled_fraction: f64,
    n_modifications: u32,
    distance_from_mid: f64,
    end_time: i64,
}

struct ActiveOrder {
    side: u8,
    price: f64,
    original_size: i32,
    remaining_size: i32,
    submit_time: i64,
    n_modifications: u32,
    total_filled: i32,
    distance_from_mid: f64,
}

#[derive(Clone)]
struct TradeEvent { side: u8, size: i32, ts: i64 }

#[derive(Clone)]
struct IcebergEvent { side: u8, size: i32, ts: i64 }

#[derive(Clone)]
struct BboSnapshot { ts: i64, bid: f64, ask: f64, bid_depth3: f64, ask_depth3: f64 }

// ─── Time-Bucketed Storage ───────────────────────────────────────────────
struct TimeBuckets<T: Clone> {
    buckets: VecDeque<(i64, Vec<T>)>,
    max_age_s: i64,
}

impl<T: Clone> TimeBuckets<T> {
    fn new(max_age_s: i64) -> Self {
        TimeBuckets { buckets: VecDeque::new(), max_age_s }
    }

    fn push(&mut self, ts_ns: i64, item: T) {
        let sec = ts_ns / NS_PER_SEC;
        if let Some(last) = self.buckets.back_mut() {
            if last.0 == sec { last.1.push(item); return; }
        }
        self.buckets.push_back((sec, vec![item]));
    }

    fn prune(&mut self, current_ns: i64) {
        let cutoff = current_ns / NS_PER_SEC - self.max_age_s;
        while let Some(front) = self.buckets.front() {
            if front.0 < cutoff { self.buckets.pop_front(); } else { break; }
        }
    }

    fn iter_since(&self, since_ns: i64) -> impl Iterator<Item = &T> {
        let since_sec = since_ns / NS_PER_SEC;
        self.buckets.iter()
            .skip_while(move |(s, _)| *s < since_sec)
            .flat_map(|(_, items)| items.iter())
    }
}

// ─── Main Engine ─────────────────────────────────────────────────────────
struct Engine {
    active: HashMap<u64, ActiveOrder>,
    completed: TimeBuckets<CompletedOrder>,
    trades: TimeBuckets<TradeEvent>,
    icebergs: TimeBuckets<IcebergEvent>,
    bbo_snaps: VecDeque<BboSnapshot>,
    recent_fills: VecDeque<(f64, i32, u8, i64)>,
    best_bid: f64,
    best_ask: f64,
    max_active: usize,
    prev_quote_rate: f64,
}

impl Engine {
    fn new() -> Self {
        Engine {
            active: HashMap::with_capacity(10_000),
            completed: TimeBuckets::new(600),
            trades: TimeBuckets::new(600),
            icebergs: TimeBuckets::new(600),
            bbo_snaps: VecDeque::with_capacity(100_000),
            recent_fills: VecDeque::with_capacity(10_000),
            best_bid: 0.0, best_ask: 0.0,
            max_active: 0, prev_quote_rate: 0.0,
        }
    }

    #[inline]
    fn mid(&self) -> f64 {
        if self.best_bid > 0.0 && self.best_ask > 0.0 {
            (self.best_bid + self.best_ask) / 2.0
        } else { 0.0 }
    }

    fn process_event(&mut self, oid: u64, action: u8, side: u8, price: f64, size: i32, ts: i64) {
        let mid = self.mid();
        match action {
            ACT_ADD => {
                let dist = if mid > 0.0 { (price - mid).abs() / TICK_SIZE } else { 0.0 };
                self.active.insert(oid, ActiveOrder {
                    side, price, original_size: size, remaining_size: size,
                    submit_time: ts, n_modifications: 0, total_filled: 0,
                    distance_from_mid: dist,
                });
                if self.active.len() > self.max_active { self.max_active = self.active.len(); }
                self.check_iceberg(price, size, side, ts);
            }
            ACT_CANCEL => {
                if let Some(ord) = self.active.remove(&oid) {
                    self.completed.push(ts, CompletedOrder {
                        side: ord.side, cancelled: true,
                        lifetime_ns: ts - ord.submit_time,
                        original_size: ord.original_size,
                        filled_fraction: ord.total_filled as f64 / ord.original_size.max(1) as f64,
                        n_modifications: ord.n_modifications,
                        distance_from_mid: ord.distance_from_mid,
                        end_time: ts,
                    });
                }
            }
            ACT_MODIFY => {
                if let Some(ord) = self.active.get_mut(&oid) {
                    ord.price = price;
                    ord.remaining_size = size;
                    ord.n_modifications += 1;
                }
            }
            ACT_TRADE | ACT_FILL => {
                self.trades.push(ts, TradeEvent { side, size, ts });
                if let Some(ord) = self.active.get_mut(&oid) {
                    ord.total_filled += size;
                    ord.remaining_size = (ord.remaining_size - size).max(0);
                    self.recent_fills.push_back((ord.price, size, ord.side, ts));
                    if self.recent_fills.len() > 10_000 { self.recent_fills.pop_front(); }
                    if ord.remaining_size <= 0 {
                        let ord = self.active.remove(&oid).unwrap();
                        self.completed.push(ts, CompletedOrder {
                            side: ord.side, cancelled: false,
                            lifetime_ns: ts - ord.submit_time,
                            original_size: ord.original_size,
                            filled_fraction: ord.total_filled as f64 / ord.original_size.max(1) as f64,
                            n_modifications: ord.n_modifications,
                            distance_from_mid: ord.distance_from_mid,
                            end_time: ts,
                        });
                    }
                }
            }
            _ => {}
        }
    }

    fn check_iceberg(&mut self, add_price: f64, add_size: i32, add_side: u8, add_ts: i64) {
        let window = 300_000_000i64;
        for &(fp, fs, fside, fts) in self.recent_fills.iter().rev() {
            if add_ts - fts > window { break; }
            if add_ts < fts { continue; }
            if fside == add_side && (fp - add_price).abs() < 1e-9 && fs > 0 {
                let ratio = add_size as f64 / fs as f64;
                if (0.7..=1.3).contains(&ratio) {
                    self.icebergs.push(add_ts, IcebergEvent { side: add_side, size: add_size, ts: add_ts });
                    return;
                }
            }
        }
    }

    fn prune(&mut self, ts: i64) {
        self.completed.prune(ts);
        self.trades.prune(ts);
        self.icebergs.prune(ts);
        let cutoff = ts - 60 * NS_PER_SEC;
        while let Some(front) = self.bbo_snaps.front() {
            if front.ts < cutoff { self.bbo_snaps.pop_front(); } else { break; }
        }
    }

    fn compute_features(&mut self, t: i64) -> [f32; N_FEATURES] {
        let mut f = [0.0f32; N_FEATURES];
        let s10 = t - 10 * NS_PER_SEC;
        let s30 = t - 30 * NS_PER_SEC;
        let s60 = t - 60 * NS_PER_SEC;
        let s5m = t - 300 * NS_PER_SEC;

        // Single pass over 60s completed orders
        let mut nc10 = 0u32; let mut nt10 = 0u32;
        let mut nc60 = 0u32; let mut nt60 = 0u32;
        let mut nf10 = 0u32; let mut nf60 = 0u32;
        let mut lt_bid: Vec<f64> = Vec::new();
        let mut lt_ask: Vec<f64> = Vec::new();
        let mut nfill30 = 0u32; let mut ntot30 = 0u32;
        let mut mods30: Vec<f64> = Vec::new();
        let mut cancel30_sizes: Vec<(i32, f64, i64)> = Vec::new(); // (size, dist, time)
        let mut all_sizes30: Vec<i32> = Vec::new();
        let mut fill_vol60 = 0.0f64;
        let mut bbo_fill60 = 0.0f64;

        for co in self.completed.iter_since(s60) {
            if co.end_time < s60 { continue; }
            nt60 += 1;
            if co.cancelled { nc60 += 1; if co.lifetime_ns < FLEETING_NS { nf60 += 1; } }
            if co.end_time >= s10 {
                nt10 += 1;
                if co.cancelled { nc10 += 1; if co.lifetime_ns < FLEETING_NS { nf10 += 1; } }
            }
            if co.end_time >= s30 {
                ntot30 += 1;
                let lt = co.lifetime_ns as f64 / 1e9;
                if co.side == SIDE_BID { lt_bid.push(lt); } else if co.side == SIDE_ASK { lt_ask.push(lt); }
                if !co.cancelled { nfill30 += 1; }
                mods30.push(co.n_modifications as f64);
                all_sizes30.push(co.original_size);
                if co.cancelled { cancel30_sizes.push((co.original_size, co.distance_from_mid, co.end_time)); }
            }
            if !co.cancelled {
                let v = co.original_size as f64 * co.filled_fraction;
                fill_vol60 += v;
                if co.distance_from_mid <= 1.0 { bbo_fill60 += v; }
            }
        }

        f[0] = nc10 as f32 / nt10.max(1) as f32;
        f[1] = nc60 as f32 / nt60.max(1) as f32;
        f[2] = nf10 as f32 / nc10.max(1) as f32;
        f[3] = nf60 as f32 / nc60.max(1) as f32;
        f[4] = median_f64(&mut lt_bid) as f32;
        f[5] = median_f64(&mut lt_ask) as f32;
        let (mlb, mla) = (f[4] as f64, f[5] as f64);
        f[6] = ((mlb - mla) / (mlb + mla + 1e-6)) as f32;
        f[7] = ntot30 as f32 / nfill30.max(1) as f32;
        let (mut sm, mut sc) = (0.0f64, 0u32);
        for ord in self.active.values() { sm += ord.n_modifications as f64; sc += 1; }
        f[8] = if sc > 0 { (sm / sc as f64) as f32 } else { 0.0 };
        f[9] = nfill30 as f32 / ntot30.max(1) as f32;
        f[10] = if mods30.is_empty() { 0.0 } else { (mods30.iter().sum::<f64>() / mods30.len() as f64) as f32 };

        // Iceberg
        let (mut ib, mut ia, mut iv) = (0u32, 0u32, 0.0f64);
        for ie in self.icebergs.iter_since(s60) {
            if ie.ts < s60 { continue; }
            if ie.side == SIDE_BID { ib += 1; } else { ia += 1; }
            iv += ie.size as f64;
        }
        f[11] = ib as f32; f[12] = ia as f32;
        f[13] = (ib as f32 - ia as f32) / ((ib + ia) as f32 + 1.0);
        f[14] = (iv / fill_vol60.max(1.0)) as f32;
        f[15] = if fill_vol60 > 0.0 { (bbo_fill60 / fill_vol60) as f32 } else { 0.0 };

        // Spoofing
        if !cancel30_sizes.is_empty() {
            let med = median_i32(&mut all_sizes30.clone());
            f[16] = cancel30_sizes.iter().filter(|c| c.0 as f64 > 2.0 * med).count() as f32 / cancel30_sizes.len() as f32;
            f[17] = cancel30_sizes.iter().filter(|c| c.1 > 3.0).count() as f32 / cancel30_sizes.len() as f32;
            let mut times: Vec<i64> = cancel30_sizes.iter().map(|c| c.2).collect();
            times.sort();
            let mut mx = 0u32; let wn = 500_000_000i64;
            let mut j = 0;
            for i in 0..times.len() {
                while j < times.len() && times[j] - times[i] <= wn { j += 1; }
                mx = mx.max((j - i) as u32);
            }
            f[18] = mx as f32 / (cancel30_sizes.len() as f64 * (0.5 / 30.0)).max(1.0) as f32;
        }

        // Flow
        let (mut b5, mut s5) = (0i64, 0i64);
        let (mut b30, mut s30) = (0i64, 0i64);
        let (mut fr, mut fo) = (0i64, 0i64);
        let mut sz30: Vec<i32> = Vec::new();
        let m15 = t - 15 * NS_PER_SEC;
        for te in self.trades.iter_since(s5m) {
            if te.ts < s5m { continue; }
            let sv = te.size as i64;
            if te.side == SIDE_BID { b5 += sv; } else { s5 += sv; }
            if te.ts >= s30 {
                if te.side == SIDE_BID { b30 += sv; } else { s30 += sv; }
                sz30.push(te.size);
                let sig = if te.side == SIDE_BID { sv } else { -sv };
                if te.ts >= m15 { fr += sig; } else { fo += sig; }
            }
        }
        let t5 = b5 + s5; let v30 = b30 + s30;
        f[20] = ((b5 - s5).abs() as f64 / t5.max(1) as f64) as f32;
        f[21] = (b30 as f64 / v30.max(1) as f64) as f32;
        f[22] = (s30 as f64 / v30.max(1) as f64) as f32;
        let nm = fr.abs().max(fo.abs()).max(1) as f64;
        f[23] = ((fr as f64 * fo as f64) / (nm * nm)) as f32;
        if !sz30.is_empty() {
            let md = median_i32(&mut sz30.clone());
            f[24] = sz30.iter().filter(|&&s| s as f64 > 5.0 * md).count() as f32 / sz30.len() as f32;
        }

        // MM Activity
        let mut abbo = 0u32;
        for co in self.completed.iter_since(s10) { if co.end_time >= s10 && co.distance_from_mid <= 1.0 { abbo += 1; } }
        let qrr = abbo as f64 / 10.0;
        f[25] = qrr as f32;
        f[26] = if self.prev_quote_rate > 0.0 { (qrr / self.prev_quote_rate) as f32 } else { 1.0 };
        self.prev_quote_rate = qrr;

        let sn10: Vec<&BboSnapshot> = self.bbo_snaps.iter().filter(|s| s.ts >= s10).collect();
        if sn10.len() >= 2 {
            let (fi, la) = (sn10.first().unwrap(), sn10.last().unwrap());
            let dt = ((la.ts - fi.ts) as f64 / 1e9).max(0.1);
            f[27] = (((la.ask - la.bid) / TICK_SIZE - (fi.ask - fi.bid) / TICK_SIZE) / dt) as f32;
            f[28] = (((la.bid_depth3 + la.ask_depth3) - (fi.bid_depth3 + fi.ask_depth3)) / dt) as f32;
        }
        let sn30: Vec<&BboSnapshot> = self.bbo_snaps.iter().filter(|s| s.ts >= s30).collect();
        if !sn30.is_empty() {
            f[29] = sn30.iter().filter(|s| (s.ask - s.bid) / TICK_SIZE <= 2.0).count() as f32 / sn30.len() as f32;
        } else { f[29] = 1.0; }

        f
    }
}

fn median_f64(v: &mut Vec<f64>) -> f64 {
    if v.is_empty() { return 0.0; }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = v.len();
    if n % 2 == 1 { v[n / 2] } else { (v[n / 2 - 1] + v[n / 2]) / 2.0 }
}

fn median_i32(v: &mut Vec<i32>) -> f64 {
    if v.is_empty() { return 1.0; }
    v.sort();
    let n = v.len();
    if n % 2 == 1 { v[n / 2] as f64 } else { (v[n / 2 - 1] + v[n / 2]) as f64 / 2.0 }
}

// ─── Python Interface ────────────────────────────────────────────────────

#[pyfunction]
fn process_day<'py>(
    py: Python<'py>,
    ts_event: PyReadonlyArray1<'py, i64>,
    action: PyReadonlyArray1<'py, u8>,
    side: PyReadonlyArray1<'py, u8>,
    price: PyReadonlyArray1<'py, f64>,
    size: PyReadonlyArray1<'py, i32>,
    order_id: PyReadonlyArray1<'py, u64>,
    instrument_id: PyReadonlyArray1<'py, u32>,
    rth_start_ns: i64,
    rth_end_ns: i64,
    target_instrument: u32,
) -> PyResult<(Py<PyArray2<f32>>, Py<PyArray1<i64>>)> {
    let ts = ts_event.as_array();
    let act = action.as_array();
    let sid = side.as_array();
    let px = price.as_array();
    let sz = size.as_array();
    let oid = order_id.as_array();
    let iid = instrument_id.as_array();
    let n = ts.len();

    let mut book = OrderBook::new();
    let mut engine = Engine::new();

    let warmup_ns = 60 * NS_PER_SEC;
    let tick_iv = NS_PER_SEC;
    let snap_iv = 100_000_000i64;

    let mut next_tick = rth_start_ns + warmup_ns;
    let mut next_snap = rth_start_ns;
    let mut last_prune: i64 = 0;

    let cap = ((rth_end_ns - rth_start_ns) / tick_iv + 1) as usize;
    let mut rows: Vec<[f32; N_FEATURES]> = Vec::with_capacity(cap);
    let mut timestamps: Vec<i64> = Vec::with_capacity(cap);

    for i in 0..n {
        let (t, a, s, p, z, o, inst) = (ts[i], act[i], sid[i], px[i], sz[i], oid[i], iid[i]);
        if target_instrument > 0 && inst != target_instrument { continue; }
        if p <= 0.0 { if a == ACT_RESET { book.reset(); } continue; }

        book.process(a, s, p, z, o);
        let (bb, ba) = (book.best_bid, book.best_ask);
        if bb > 0.0 && ba > 0.0 { engine.best_bid = bb; engine.best_ask = ba; }
        engine.process_event(o, a, s, p, z, t);

        if t - last_prune > 10 * NS_PER_SEC { engine.prune(t); last_prune = t; }

        if t >= rth_start_ns && t >= next_snap && t < rth_end_ns {
            if bb > 0.0 && ba > 0.0 {
                let (bd, ad) = book.top3_depth();
                engine.bbo_snaps.push_back(BboSnapshot {
                    ts: t, bid: bb, ask: ba,
                    bid_depth3: bd[0]+bd[1]+bd[2], ask_depth3: ad[0]+ad[1]+ad[2],
                });
            }
            next_snap += snap_iv;
        }

        while t >= next_tick && next_tick < rth_end_ns {
            rows.push(engine.compute_features(next_tick));
            timestamps.push(next_tick);
            next_tick += tick_iv;
        }
    }

    let nr = rows.len();
    let mut arr = Array2::<f32>::zeros((nr, N_FEATURES));
    for (i, row) in rows.iter().enumerate() {
        for j in 0..N_FEATURES { arr[[i, j]] = row[j]; }
    }
    Ok((arr.into_pyarray(py).into(), Array1::from_vec(timestamps).into_pyarray(py).into()))
}

#[pyfunction]
fn compute_mamba_bins<'py>(
    py: Python<'py>,
    ts_event: PyReadonlyArray1<'py, i64>,
    action: PyReadonlyArray1<'py, u8>,
    side: PyReadonlyArray1<'py, u8>,
    price: PyReadonlyArray1<'py, f64>,
    size: PyReadonlyArray1<'py, i32>,
    order_id: PyReadonlyArray1<'py, u64>,
    instrument_id: PyReadonlyArray1<'py, u32>,
    rth_start_ns: i64,
    rth_end_ns: i64,
    target_instrument: u32,
) -> PyResult<Py<PyArray2<f32>>> {
    let ts = ts_event.as_array();
    let act = action.as_array();
    let sid = side.as_array();
    let px = price.as_array();
    let sz = size.as_array();
    let oid = order_id.as_array();
    let iid = instrument_id.as_array();
    let n = ts.len();

    let bw: i64 = 100_000_000;
    let nb = ((rth_end_ns - rth_start_ns) / bw) as usize;
    let mut bins = Array2::<f32>::zeros((nb, 20));
    let mut book = OrderBook::new();
    let mut cb: usize = 0;
    let mut be = rth_start_ns + bw;

    let (mut bva, mut ava) = (0i64, 0i64);
    let (mut ba_cnt, mut aa_cnt) = (0i32, 0i32);
    let (mut bc, mut ac) = (0i32, 0i32);
    let (mut tb, mut ts_vol) = (0i64, 0i64);
    let mut ne = 0i32;
    let mut ltt = rth_start_ns;

    for i in 0..n {
        let (t, a, s, p, z, o, inst) = (ts[i], act[i], sid[i], px[i], sz[i], oid[i], iid[i]);
        if target_instrument > 0 && inst != target_instrument { continue; }
        if p <= 0.0 { if a == ACT_RESET { book.reset(); } continue; }
        book.process(a, s, p, z, o);
        if t < rth_start_ns { continue; }

        while t >= be && cb < nb {
            // finalize
            let (bb, bask) = (book.best_bid, book.best_ask);
            let mid = if bb > 0.0 && bask > 0.0 { (bb + bask) / 2.0 } else { 0.0 };
            let tot = tb + ts_vol;
            bins[[cb, 0]] = (bva - ava) as f32;
            bins[[cb, 3]] = (bva - ava) as f32 / (bva + ava).max(1) as f32;
            if mid > 0.0 && (book.best_bid_sz + book.best_ask_sz) > 0 {
                let mp = (bask * book.best_bid_sz as f64 + bb * book.best_ask_sz as f64) / (book.best_bid_sz + book.best_ask_sz) as f64;
                bins[[cb, 4]] = ((mp - mid) / TICK_SIZE) as f32;
            }
            if bb > 0.0 && bask > 0.0 { bins[[cb, 5]] = ((bask - bb) / TICK_SIZE) as f32; }
            bins[[cb, 6]] = (bc + ac) as f32 / tot.max(1) as f32;
            bins[[cb, 7]] = (1.0 + tot as f64).ln() as f32;
            bins[[cb, 8]] = (tb - ts_vol) as f32 / tot.max(1) as f32;
            bins[[cb, 9]] = (1.0 + ne as f64).ln() as f32;
            let (bd, ad) = book.top3_depth();
            for k in 0..3 { bins[[cb, 10+k]] = bd[k] as f32; bins[[cb, 13+k]] = ad[k] as f32; }
            bins[[cb, 16]] = ba_cnt as f32 / bc.max(1) as f32;
            bins[[cb, 17]] = aa_cnt as f32 / ac.max(1) as f32;
            let bs = be - bw;
            if ltt < bs { bins[[cb, 18]] = (1.0 + (bs - ltt) as f64).ln() as f32; }
            bins[[cb, 19]] = (tb - ts_vol).abs() as f32 / tot.max(1) as f32;

            bva = 0; ava = 0; ba_cnt = 0; aa_cnt = 0; bc = 0; ac = 0; tb = 0; ts_vol = 0; ne = 0;
            cb += 1; be += bw;
        }
        if cb >= nb { break; }

        ne += 1;
        match a {
            ACT_ADD => { if s == SIDE_BID { ba_cnt += 1; bva += z as i64; } else { aa_cnt += 1; ava += z as i64; } }
            ACT_CANCEL => { if s == SIDE_BID { bc += 1; } else { ac += 1; } }
            ACT_TRADE | ACT_FILL => { if s == SIDE_BID { tb += z as i64; } else { ts_vol += z as i64; } ltt = t; }
            _ => {}
        }
    }

    Ok(bins.into_pyarray(py).into())
}

// ─── Actor Features ──────────────────────────────────────────────────────

const N_ACTOR_PER_CLUSTER: usize = 5; // active, flow, activation, intensity, size_anom
const N_ACTOR_AGG: usize = 3; // n_active, hhi, mm_withdrawal

struct ActorEngine {
    n_clusters: usize,
    centroids_scaled: Vec<[f32; 5]>,
    scaler_mean: [f32; 5],
    scaler_scale: [f32; 5],
    mm_indices: Vec<usize>,
    // Per-cluster order buffers: (ts, side, size)
    cluster_orders: Vec<VecDeque<(i64, u8, i32)>>,
    // EMA for intensity and size
    ema_rate: Vec<f64>,
    ema_size: Vec<f64>,
}

impl ActorEngine {
    fn new(centroids_scaled: Vec<[f32; 5]>, scaler_mean: [f32; 5], scaler_scale: [f32; 5],
           mm_indices: Vec<usize>) -> Self {
        let nc = centroids_scaled.len();
        ActorEngine {
            n_clusters: nc,
            centroids_scaled, scaler_mean, scaler_scale, mm_indices,
            cluster_orders: (0..nc).map(|_| VecDeque::with_capacity(10000)).collect(),
            ema_rate: vec![0.01; nc],
            ema_size: vec![1.0; nc],
        }
    }

    fn assign_cluster(&self, co: &CompletedOrder) -> usize {
        let feat = [
            (1.0 + co.original_size.max(0) as f32).ln(),
            (1.0 + (co.lifetime_ns.max(0) as f64 / 1e9) as f32).ln(),
            co.n_modifications as f32,
            co.filled_fraction as f32,
            (1.0 + co.distance_from_mid.max(0.0) as f32).ln(),
        ];
        let scaled: [f32; 5] = [
            (feat[0] - self.scaler_mean[0]) / self.scaler_scale[0],
            (feat[1] - self.scaler_mean[1]) / self.scaler_scale[1],
            (feat[2] - self.scaler_mean[2]) / self.scaler_scale[2],
            (feat[3] - self.scaler_mean[3]) / self.scaler_scale[3],
            (feat[4] - self.scaler_mean[4]) / self.scaler_scale[4],
        ];
        let mut best = 0usize;
        let mut best_dist = f32::MAX;
        for (i, c) in self.centroids_scaled.iter().enumerate() {
            let d: f32 = (0..5).map(|j| (scaled[j] - c[j]).powi(2)).sum();
            if d < best_dist { best_dist = d; best = i; }
        }
        best
    }

    fn add_order(&mut self, cidx: usize, ts: i64, side: u8, size: i32) {
        self.cluster_orders[cidx].push_back((ts, side, size));
    }

    fn prune(&mut self, current_ts: i64) {
        let cutoff = current_ts - 600 * NS_PER_SEC;
        for buf in &mut self.cluster_orders {
            while let Some(&(t, _, _)) = buf.front() {
                if t < cutoff { buf.pop_front(); } else { break; }
            }
        }
    }

    fn compute_features(&mut self, t: i64) -> Vec<f32> {
        let s30 = t - 30 * NS_PER_SEC;
        let s5m = t - 300 * NS_PER_SEC;
        let s5m_end = s5m + 30 * NS_PER_SEC; // 30s window ending 5m ago
        let nc = self.n_clusters;
        let alpha = 0.001f64;

        let n_feat = nc * N_ACTOR_PER_CLUSTER + N_ACTOR_AGG;
        let mut f = vec![0.0f32; n_feat];

        let mut active_count = 0u32;
        let mut abs_flows = vec![0.0f64; nc];
        let mut mm_rate = 0.0f64;

        for i in 0..nc {
            let buf = &self.cluster_orders[i];
            let mut count_30 = 0i32;
            let mut net_flow = 0.0f64;
            let mut sizes: Vec<i32> = Vec::new();
            let mut count_5m_window = 0i32;

            for &(ts, side, size) in buf.iter().rev() {
                if ts < s5m { break; }
                if ts >= s30 {
                    count_30 += 1;
                    let signed = if side == SIDE_BID { size as f64 } else { -(size as f64) };
                    net_flow += signed;
                    sizes.push(size);
                } else if ts >= s5m && ts < s5m_end {
                    count_5m_window += 1;
                }
            }

            let base = i * N_ACTOR_PER_CLUSTER;
            let active = count_30 >= 5;

            // active_now
            f[base] = if active { 1.0 } else { 0.0 };

            // net_flow_30s
            f[base + 1] = net_flow as f32;

            // activation_change
            let was_active = count_5m_window >= 5;
            f[base + 2] = if active && !was_active { 1.0 } else { 0.0 };

            // intensity
            let rate = count_30 as f64 / 30.0;
            self.ema_rate[i] = alpha * rate + (1.0 - alpha) * self.ema_rate[i];
            let ema_r = self.ema_rate[i].max(0.01);
            f[base + 3] = (rate / ema_r) as f32;

            // size_anomaly
            let cur_mean = if sizes.is_empty() { 0.0 } else { sizes.iter().sum::<i32>() as f64 / sizes.len() as f64 };
            self.ema_size[i] = alpha * cur_mean.max(1.0) + (1.0 - alpha) * self.ema_size[i];
            f[base + 4] = (cur_mean / self.ema_size[i].max(1.0)) as f32;

            // Aggregation helpers
            if active { active_count += 1; }
            abs_flows[i] = net_flow.abs();

            if self.mm_indices.contains(&i) {
                mm_rate += rate;
            }
        }

        let agg_base = nc * N_ACTOR_PER_CLUSTER;

        // n_active_actor_types
        f[agg_base] = active_count as f32;

        // hhi_actor_flow
        let total_flow: f64 = abs_flows.iter().sum();
        if total_flow > 0.0 {
            let hhi: f64 = abs_flows.iter().map(|&af| (af / total_flow).powi(2)).sum();
            f[agg_base + 1] = hhi as f32;
        }

        // mm_withdrawal_score
        let mm_ema: f64 = self.mm_indices.iter().map(|&i| self.ema_rate[i]).sum();
        if mm_ema > 0.01 {
            f[agg_base + 2] = (1.0 - mm_rate / mm_ema) as f32;
        }

        f
    }
}

/// Process actor features for one day.
/// centroids_scaled: (n_clusters, 5) float32
/// scaler_mean/scale: (5,) float32
/// mm_indices: list of cluster indices that are MM proxies
#[pyfunction]
fn process_actor_day<'py>(
    py: Python<'py>,
    ts_event: PyReadonlyArray1<'py, i64>,
    action: PyReadonlyArray1<'py, u8>,
    side: PyReadonlyArray1<'py, u8>,
    price: PyReadonlyArray1<'py, f64>,
    size: PyReadonlyArray1<'py, i32>,
    order_id: PyReadonlyArray1<'py, u64>,
    instrument_id: PyReadonlyArray1<'py, u32>,
    rth_start_ns: i64,
    rth_end_ns: i64,
    target_instrument: u32,
    centroids_scaled: PyReadonlyArray1<'py, f32>,  // flattened (n_clusters*5,)
    scaler_mean: PyReadonlyArray1<'py, f32>,        // (5,)
    scaler_scale_arr: PyReadonlyArray1<'py, f32>,   // (5,)
    mm_indices_arr: PyReadonlyArray1<'py, i32>,      // MM cluster indices
) -> PyResult<(Py<PyArray2<f32>>, Py<PyArray1<i64>>)> {
    let ts = ts_event.as_array();
    let act = action.as_array();
    let sid = side.as_array();
    let px = price.as_array();
    let sz = size.as_array();
    let oid = order_id.as_array();
    let iid = instrument_id.as_array();
    let n = ts.len();

    let sm_arr = scaler_mean.as_array();
    let ss_arr = scaler_scale_arr.as_array();
    let smean = [sm_arr[0], sm_arr[1], sm_arr[2], sm_arr[3], sm_arr[4]];
    let sscale = [ss_arr[0], ss_arr[1], ss_arr[2], ss_arr[3], ss_arr[4]];

    let cent_flat = centroids_scaled.as_array();
    let nc = cent_flat.len() / 5;
    let mut centroids: Vec<[f32; 5]> = Vec::with_capacity(nc);
    for i in 0..nc {
        centroids.push([cent_flat[i*5], cent_flat[i*5+1], cent_flat[i*5+2], cent_flat[i*5+3], cent_flat[i*5+4]]);
    }

    let mm_arr = mm_indices_arr.as_array();
    let mm_idx: Vec<usize> = mm_arr.iter().map(|&x| x as usize).collect();

    let mut book = OrderBook::new();
    let mut engine = Engine::new();
    let mut actors = ActorEngine::new(centroids, smean, sscale, mm_idx);

    let warmup = 60 * NS_PER_SEC;
    let tick_iv = NS_PER_SEC;
    let mut next_tick = rth_start_ns + warmup;
    let mut last_prune: i64 = 0;

    let n_actor_feat = nc * N_ACTOR_PER_CLUSTER + N_ACTOR_AGG;
    let cap = ((rth_end_ns - rth_start_ns) / tick_iv + 1) as usize;
    let mut rows: Vec<Vec<f32>> = Vec::with_capacity(cap);
    let mut timestamps: Vec<i64> = Vec::with_capacity(cap);

    for i in 0..n {
        let (t, a, s, p, z, o, inst) = (ts[i], act[i], sid[i], px[i], sz[i], oid[i], iid[i]);
        if target_instrument > 0 && inst != target_instrument { continue; }
        if p <= 0.0 { if a == ACT_RESET { book.reset(); } continue; }

        book.process(a, s, p, z, o);
        let (bb, ba) = (book.best_bid, book.best_ask);
        if bb > 0.0 && ba > 0.0 { engine.best_bid = bb; engine.best_ask = ba; }
        engine.process_event(o, a, s, p, z, t);

        // Check for completed order → assign cluster
        // We detect completion by checking if the order was removed from active
        // Hack: re-check the same logic as engine for cancel/fill completion
        if a == ACT_CANCEL || ((a == ACT_TRADE || a == ACT_FILL) && !engine.active.contains_key(&o)) {
            // Order just completed. Get info from the last completed entry.
            if let Some(co) = engine.completed.iter_since(t - 1).last() {
                if co.end_time == t {
                    let cidx = actors.assign_cluster(co);
                    if cidx < nc {
                        actors.add_order(cidx, t, co.side, co.original_size);
                    }
                }
            }
        }

        if t - last_prune > 10 * NS_PER_SEC {
            engine.prune(t);
            actors.prune(t);
            last_prune = t;
        }

        while t >= next_tick && next_tick < rth_end_ns {
            rows.push(actors.compute_features(next_tick));
            timestamps.push(next_tick);
            next_tick += tick_iv;
        }
    }

    let nr = rows.len();
    let mut arr = Array2::<f32>::zeros((nr, n_actor_feat));
    for (i, row) in rows.iter().enumerate() {
        for j in 0..n_actor_feat.min(row.len()) { arr[[i, j]] = row[j]; }
    }
    Ok((arr.into_pyarray(py).into(), Array1::from_vec(timestamps).into_pyarray(py).into()))
}

#[pymodule]
fn rust_engine(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(process_day, m)?)?;
    m.add_function(wrap_pyfunction!(compute_mamba_bins, m)?)?;
    m.add_function(wrap_pyfunction!(process_actor_day, m)?)?;
    Ok(())
}
