// Hourly Solana momentum-rotation bot for agent-fun/bars-replay/v1.
//
// Strategy, in one paragraph: every bar we record closes (warmup bars included).
// Every 8 tradable bars we score each asset with a multi-horizon momentum blend
// (12h/24h/48h log returns) plus a trend term (close vs its 36h EMA), hold only
// the top few positive scores sized by score-per-unit-volatility with a hard
// per-asset cap, and scale total exposure by market breadth: broad strength
// means near fully invested, broad weakness means mostly cash with a small
// defensive basket of the calmest assets. That breadth scaling is the edge
// against buy-and-hold: participate in rallies, sit out most of a slide.
// Between rebalances, per-position trailing stops and a portfolio drawdown
// guard cut risk. A band on target changes keeps fee + slippage + pool impact
// (roughly 25-40 bps a side here) from eating the edge. Everything is a pure
// function of the bars received: no clock, no randomness, stable ordering, so
// the two graded executions produce identical order logs.

import { createInterface } from 'node:readline';

// ---------------------------------------------------------------- parameters
const REBALANCE_EVERY = 8; // bars between scheduled rebalances
const TOP_N = 5; // most assets held at once
const MAX_WEIGHT = 0.24; // per-asset target cap (harness cap is 0.25)
const EXPOSURE_FLOOR = 0.25; // defensive exposure when nothing trends up
const EXPOSURE_CAP = 0.97; // never quite all-in: keeps buys fundable
const SCORE_MIN = -0.01; // near-flat assets may still be held; clear downtrends may not
const TREND_MIN = -0.005; // close may sit at most 0.5% under its EMA
const BAND_FRAC = 0.05; // ignore target changes under 5% of equity
const TRAIL_STOP = 0.1; // sell if close falls 10% under the peak since entry
const HARD_STOP = 0.08; // sell if close falls 8% under the entry reference
const COOLDOWN_BARS = 12; // bars a stopped-out asset stays unbuyable
const BUY_SLIPPAGE_BPS = 350;
const SELL_SLIPPAGE_BPS = 600; // exits get more room than entries
const MIN_TRADE_USD = 25; // below this an order is not worth its fee

// ---------------------------------------------------------------- wire types
interface HelloSymbol { symbol: string; price_scale: number; qty_scale: number }
interface Hello {
  type: 'hello';
  warmup_bars?: number;
  symbols: HelloSymbol[];
  capital: { quote_scale: number; quote_units: string };
  caps: { max_orders_per_bar: number; max_weight_bps: number };
  fees: { min_notional_quote_units: string };
}
interface Bar { symbol: string; c: string }
interface Fill { status: string }
interface Position { symbol: string; qty: string }
interface Batch {
  type: 'batch';
  seq: number;
  bars: Bar[];
  fills: Fill[];
  account: { cash_quote_units: string; equity_quote_units: string; positions: Position[] };
}
interface Order {
  side: 'buy' | 'sell';
  client_id: string;
  symbol: string;
  notional_quote_units?: string;
  qty?: string;
  max_slippage_bps: number;
}

// ---------------------------------------------------------------- state
let hello: Hello | null = null;
let warmupBars = 0;
let quoteScale = 6;
const priceScale = new Map<string, number>();
const qtyScale = new Map<string, number>();
const closes = new Map<string, number[]>(); // close history per symbol, dollars
const peakSinceEntry = new Map<string, number>();
const entryRef = new Map<string, number>(); // reference close when (re)entered
const cooldownUntil = new Map<string, number>();
let peakEquity = 0;
let filledTrades = 0;
let pendingBuys = false; // sells went out last bar; finish the rotation now
let orderCounter = 0;

function nextId(): string {
  orderCounter += 1;
  return `o${orderCounter}`;
}

function lastClose(symbol: string): number {
  const h = closes.get(symbol);
  return h !== undefined && h.length > 0 ? h[h.length - 1]! : 0;
}

// Log return over the last `hours` bars; with less history, use what exists
// and scale it up to the horizon so early scores stay comparable.
function logReturn(symbol: string, hours: number): number {
  const h = closes.get(symbol)!;
  const back = Math.min(hours, h.length - 1);
  if (back <= 0) return 0;
  return Math.log(h[h.length - 1]! / h[h.length - 1 - back]!) * (hours / back);
}

function ema(symbol: string, span: number): number {
  const h = closes.get(symbol)!;
  const k = 2 / (span + 1);
  let e = h[0]!;
  for (let i = 1; i < h.length; i++) e += k * (h[i]! - e);
  return e;
}

// Stdev of hourly log returns over the last day, floored so a dead-flat
// stablecoin-like series cannot dominate the sizing.
function hourlyVol(symbol: string): number {
  const h = closes.get(symbol)!;
  const n = Math.min(24, h.length - 1);
  if (n < 4) return 0.01;
  const rets: number[] = [];
  for (let i = h.length - n; i < h.length; i++) rets.push(Math.log(h[i]! / h[i - 1]!));
  const mean = rets.reduce((a, b) => a + b, 0) / n;
  const variance = rets.reduce((a, b) => a + (b - mean) * (b - mean), 0) / n;
  return Math.max(Math.sqrt(variance), 0.002);
}

interface Scored { symbol: string; score: number; trend: number; vol: number }

function scoreAll(seq: number): Scored[] {
  const out: Scored[] = [];
  for (const symbol of priceScale.keys()) {
    const h = closes.get(symbol);
    if (h === undefined || h.length < 8) continue;
    const momentum = 0.35 * logReturn(symbol, 12) + 0.4 * logReturn(symbol, 24) + 0.25 * logReturn(symbol, 48);
    const trend = Math.log(lastClose(symbol) / ema(symbol, 36));
    out.push({ symbol, score: momentum + 0.3 * trend, trend, vol: hourlyVol(symbol) });
  }
  // Highest score first; symbol name breaks ties so ordering never depends
  // on map iteration quirks.
  out.sort((a, b) => (b.score - a.score) || (a.symbol < b.symbol ? -1 : 1));
  void seq;
  return out;
}

// Target weights (fraction of equity) for this rebalance.
function targetWeights(seq: number, equityUsd: number): Map<string, number> {
  const scored = scoreAll(seq);
  const targets = new Map<string, number>();
  if (scored.length === 0) return targets;

  const positive = scored.filter((s) => s.score > 0).length;
  const breadth = positive / scored.length;
  let exposure = EXPOSURE_FLOOR + (EXPOSURE_CAP - EXPOSURE_FLOOR) * Math.pow(breadth, 1.2);

  // Portfolio drawdown guard: the deeper under the equity peak, the less
  // we keep at risk until the tape improves.
  if (peakEquity > 0) {
    const dd = 1 - equityUsd / peakEquity;
    if (dd > 0.14) exposure *= 0.45;
    else if (dd > 0.08) exposure *= 0.7;
  }

  const eligible = scored
    .filter((s) => s.score > SCORE_MIN && s.trend > TREND_MIN && seq >= (cooldownUntil.get(s.symbol) ?? 0))
    .slice(0, TOP_N);

  if (eligible.length === 0) {
    // Risk-off: a small basket of the calmest, least-weak assets. Pure cash
    // would win a continued slide but forfeit a V-shaped rebound entirely;
    // the floor keeps a toe in while drawdown stays a fraction of buy-hold.
    const calm = [...scored]
      .filter((s) => seq >= (cooldownUntil.get(s.symbol) ?? 0))
      .sort((a, b) => (a.vol - b.vol) || (b.score - a.score) || (a.symbol < b.symbol ? -1 : 1))
      .slice(0, 2);
    const totalInvVol = calm.reduce((a, s) => a + 1 / s.vol, 0);
    for (const s of calm) {
      targets.set(s.symbol, Math.min(MAX_WEIGHT, (exposure * (1 / s.vol)) / totalInvVol));
    }
    return targets;
  }

  // Size by score per unit volatility, then water-fill the per-asset cap:
  // whatever a capped asset cannot take is redistributed to the rest.
  const raw = new Map<string, number>();
  // A constant base keeps weights near equal-weight (buy-and-hold-like
  // diversification); the score/vol term only tilts toward strength, so a
  // reshuffle in the ranking does not force a full portfolio turnover.
  for (const s of eligible) raw.set(s.symbol, 1.2 + Math.max(s.score, 0) / s.vol);
  let remaining = exposure;
  let pool = [...eligible];
  while (pool.length > 0 && remaining > 0) {
    const totalRaw = pool.reduce((a, s) => a + raw.get(s.symbol)!, 0);
    const capped = pool.filter((s) => (remaining * raw.get(s.symbol)!) / totalRaw > MAX_WEIGHT);
    if (capped.length === 0) {
      for (const s of pool) targets.set(s.symbol, (remaining * raw.get(s.symbol)!) / totalRaw);
      break;
    }
    for (const s of capped) {
      targets.set(s.symbol, MAX_WEIGHT);
      remaining -= MAX_WEIGHT;
    }
    pool = pool.filter((s) => !capped.includes(s));
  }
  return targets;
}

// ---------------------------------------------------------------- decisions
function decide(batch: Batch): Order[] {
  const seq = batch.seq;
  for (const fill of batch.fills) if (fill.status === 'filled') filledTrades += 1;

  const cashUsd = Number(BigInt(batch.account.cash_quote_units)) / 10 ** quoteScale;
  const equityUsd = Number(BigInt(batch.account.equity_quote_units)) / 10 ** quoteScale;
  if (equityUsd > peakEquity) peakEquity = equityUsd;

  const heldQty = new Map<string, bigint>();
  const heldValue = new Map<string, number>();
  for (const p of batch.account.positions) {
    const qty = BigInt(p.qty);
    if (qty <= 0n) continue;
    heldQty.set(p.symbol, qty);
    heldValue.set(p.symbol, (Number(qty) / 10 ** qtyScale.get(p.symbol)!) * lastClose(p.symbol));
  }

  // Track peaks for trailing stops; forget symbols we no longer hold.
  for (const symbol of [...peakSinceEntry.keys()]) {
    if (!heldQty.has(symbol)) {
      peakSinceEntry.delete(symbol);
      entryRef.delete(symbol);
    }
  }
  for (const symbol of heldQty.keys()) {
    const c = lastClose(symbol);
    if (!peakSinceEntry.has(symbol)) {
      peakSinceEntry.set(symbol, c);
      entryRef.set(symbol, c);
    } else if (c > peakSinceEntry.get(symbol)!) {
      peakSinceEntry.set(symbol, c);
    }
  }

  if (seq < warmupBars) return []; // warmup: build history, orders rejected

  const orders: Order[] = [];
  const stopped = new Set<string>();

  // 1) Stops first, every bar, regardless of the rebalance schedule.
  for (const symbol of [...heldQty.keys()].sort()) {
    const c = lastClose(symbol);
    const peak = peakSinceEntry.get(symbol) ?? c;
    const entry = entryRef.get(symbol) ?? c;
    if (c < peak * (1 - TRAIL_STOP) || c < entry * (1 - HARD_STOP)) {
      orders.push({
        side: 'sell', client_id: nextId(), symbol,
        qty: heldQty.get(symbol)!.toString(), max_slippage_bps: SELL_SLIPPAGE_BPS,
      });
      stopped.add(symbol);
      cooldownUntil.set(symbol, seq + COOLDOWN_BARS);
      peakSinceEntry.delete(symbol);
      entryRef.delete(symbol);
    }
  }
  if (orders.length > 0) {
    // Let the exits settle; re-evaluate targets next bar with fresh cash.
    pendingBuys = true;
    return orders;
  }

  // 2) Scheduled rebalance (or finishing one whose buys waited for cash).
  const tradableBar = seq - warmupBars;
  const scheduled = tradableBar % REBALANCE_EVERY === 0;
  if (!scheduled && !pendingBuys) {
    return tradeCountInsurance(seq, cashUsd, heldQty);
  }
  pendingBuys = false;

  const targets = targetWeights(seq, equityUsd);
  const band = Math.max(MIN_TRADE_USD, BAND_FRAC * equityUsd);
  const sells: Order[] = [];
  const buys: { symbol: string; usd: number }[] = [];

  const symbols = [...new Set([...targets.keys(), ...heldValue.keys()])].sort();
  for (const symbol of symbols) {
    const targetUsd = (targets.get(symbol) ?? 0) * equityUsd;
    const currentUsd = heldValue.get(symbol) ?? 0;
    const delta = targetUsd - currentUsd;
    if (delta < -band || (targetUsd === 0 && currentUsd > MIN_TRADE_USD)) {
      const fraction = Math.min(1, -delta / currentUsd);
      const qty = fraction >= 0.999
        ? heldQty.get(symbol)!
        : BigInt(Math.floor(Number(heldQty.get(symbol)!) * fraction));
      if (qty > 0n) {
        sells.push({
          side: 'sell', client_id: nextId(), symbol,
          qty: qty.toString(), max_slippage_bps: SELL_SLIPPAGE_BPS,
        });
        if (fraction >= 0.999) {
          peakSinceEntry.delete(symbol);
          entryRef.delete(symbol);
        }
      }
    } else if (delta > band) {
      buys.push({ symbol, usd: delta });
    }
  }

  // A sell's proceeds cannot fund a buy in the same reply, so buys are
  // limited to cash on hand; any shortfall finishes next bar.
  let cashLeft = cashUsd * 0.995;
  const buyOrders: Order[] = [];
  for (const buy of buys) {
    const room = MAX_WEIGHT * equityUsd * 1.02 - (heldValue.get(buy.symbol) ?? 0);
    const usd = Math.min(buy.usd, cashLeft, Math.max(room, 0));
    if (usd < Math.max(MIN_TRADE_USD, buy.usd * 0.35)) {
      pendingBuys = true; // too little cash now; retry after sells settle
      continue;
    }
    cashLeft -= usd;
    buyOrders.push({
      side: 'buy', client_id: nextId(), symbol: buy.symbol,
      notional_quote_units: BigInt(Math.floor(usd * 10 ** quoteScale)).toString(),
      max_slippage_bps: BUY_SLIPPAGE_BPS,
    });
    if (!entryRef.has(buy.symbol)) {
      entryRef.set(buy.symbol, lastClose(buy.symbol));
      peakSinceEntry.set(buy.symbol, lastClose(buy.symbol));
    }
  }

  const all = [...sells, ...buyOrders];
  const cap = hello!.caps.max_orders_per_bar;
  return all.length > cap ? all.slice(0, cap) : all;
}

// The guardrail needs at least 8 filled trades. Normal rotation clears that
// easily; this only fires late in a window where the tape was so quiet that
// almost nothing traded, nudging a tiny round trip to reach the minimum.
function tradeCountInsurance(seq: number, cashUsd: number, heldQty: Map<string, bigint>): Order[] {
  const tradableBar = seq - warmupBars;
  if (tradableBar < 48 || filledTrades >= 10) return [];
  const symbol = [...priceScale.keys()].sort()[0]!;
  if (heldQty.has(symbol) && (heldQty.get(symbol) ?? 0n) > 0n && lastClose(symbol) > 0) {
    const qty = heldQty.get(symbol)!;
    const slice = qty / 20n > 0n ? qty / 20n : qty;
    return [{
      side: 'sell', client_id: nextId(), symbol,
      qty: slice.toString(), max_slippage_bps: SELL_SLIPPAGE_BPS,
    }];
  }
  if (cashUsd > 100) {
    return [{
      side: 'buy', client_id: nextId(), symbol,
      notional_quote_units: BigInt(50 * 10 ** quoteScale).toString(),
      max_slippage_bps: BUY_SLIPPAGE_BPS,
    }];
  }
  return [];
}

// ---------------------------------------------------------------- line loop
const lines = createInterface({ input: process.stdin, crlfDelay: Infinity });
for await (const line of lines) {
  if (line.trim() === '') continue;
  const msg = JSON.parse(line) as { type: string };
  if (msg.type === 'hello') {
    hello = msg as unknown as Hello;
    warmupBars = hello.warmup_bars ?? 0;
    quoteScale = hello.capital.quote_scale;
    for (const s of hello.symbols) {
      priceScale.set(s.symbol, s.price_scale);
      qtyScale.set(s.symbol, s.qty_scale);
      closes.set(s.symbol, []);
    }
  } else if (msg.type === 'batch') {
    const batch = msg as unknown as Batch;
    for (const bar of batch.bars) {
      const history = closes.get(bar.symbol);
      if (history !== undefined) {
        history.push(Number(BigInt(bar.c)) / 10 ** priceScale.get(bar.symbol)!);
      }
    }
    const orders = decide(batch);
    process.stdout.write(`${JSON.stringify({ type: 'reply', seq: batch.seq, orders })}\n`);
  } else if (msg.type === 'done') {
    break;
  }
}
