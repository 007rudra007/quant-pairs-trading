'use client';

import React, { useState, useEffect, useRef } from 'react';

const API = 'http://localhost:8000';

// ── Types ──────────────────────────────────────────────────────────
interface LogEntry { id: string; ts: string; type: 'BUY'|'SELL'|'INFO'|'WARN'; msg: string; }
interface EquityPoint { date: string; equity: number; }
interface TradeRow { ts: string; ticker: string; side: string; qty: number; price: number; comm: number; slip: number; }

interface ApiResult {
  ticker_a: string; ticker_b: string; n_bars: number;
  date_range: { start: string; end: string; };
  cointegration: { t_stat: number; p_value: number; adf_pvalue: number; verdict: string; cointegrated: boolean; };
  hedge_ratio: { ols_beta: number; ols_r2: number; kalman_beta: number; beta_range: [number,number]; beta_std: number; };
  zscore: { current: number; signal: string; };
  garch: { omega?: number; alpha1?: number; beta1?: number; current_vol?: number; mean_vol?: number; };
  backtest: { initial_capital: number; final_equity: number; total_return_pct: number; signals: number; orders: number; total_slippage: number; total_commissions: number; total_friction: number; };
  risk: { total_return: number; ann_return: number; sharpe: number; sortino: number; calmar: number; max_drawdown: number; var_99: number; cvar_99: number; worst_day: number; best_day: number; win_rate: number; kurtosis: number; skewness: number; winning_days: number; losing_days: number; };
  equity_curve: EquityPoint[];
  trades: TradeRow[];
}

interface Params {
  tickerA: string; tickerB: string;
  entryZ: number; exitZ: number; stopZ: number;
  lookback: number; posSize: number;
}

const PRESETS: Record<string, Partial<Params>> = {
  'HDFC/ICICI': { tickerA: 'HDFCBANK.NS', tickerB: 'ICICIBANK.NS' },
  'SBI/AXIS':   { tickerA: 'SBIN.NS',     tickerB: 'AXISBANK.NS' },
  'INFY/TCS':   { tickerA: 'INFY.NS',     tickerB: 'TCS.NS' },
  'KOTAK/HDFC': { tickerA: 'KOTAKBANK.NS',tickerB: 'HDFCBANK.NS' },
};

const DEFAULT: Params = { tickerA: 'HDFCBANK.NS', tickerB: 'ICICIBANK.NS', entryZ: 2.0, exitZ: 0.0, stopZ: 4.0, lookback: 5, posSize: 100 };

function now() { return new Date().toISOString().substring(11, 19); }

// ── Component ──────────────────────────────────────────────────────
export default function TerminalUI() {
  const [draft, setDraft] = useState<Params>(DEFAULT);
  const [time, setTime] = useState('');

  // Real data from API
  const [result, setResult] = useState<ApiResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [apiOnline, setApiOnline] = useState(false);

  // Live Z-score drift (simulated between API calls)
  const [liveZ, setLiveZ] = useState<number>(1.85);
  const [logs, setLogs] = useState<LogEntry[]>([]);

  // Clock
  useEffect(() => {
    setLogs([{ id: 'init', ts: now(), type: 'INFO', msg: 'System initialised — click RUN BACKTEST' }]);
    const t = setInterval(() => setTime(new Date().toUTCString().slice(0, -4)), 1000);
    return () => clearInterval(t);
  }, []);

  // Ping API health on load
  useEffect(() => {
    fetch(`${API}/api/health`)
      .then(r => r.ok && setApiOnline(true))
      .catch(() => setApiOnline(false));
  }, []);

  // Drift liveZ slightly between backtest runs, or use real value
  useEffect(() => {
    const t = setInterval(() => {
      setLiveZ(prev => {
        if (result) return result.zscore.current + (Math.random() * 0.06 - 0.03);
        return Math.max(-4.5, Math.min(4.5, prev + (Math.random() * 0.12 - 0.06)));
      });
    }, 1500);
    return () => clearInterval(t);
  }, [result]);

  // ── Run Backtest ────────────────────────────────────────────────
  const handleRun = async () => {
    setLoading(true);
    setError(null);

    const body = {
      ticker_a: draft.tickerA,
      ticker_b: draft.tickerB,
      entry_z: draft.entryZ,
      exit_z: draft.exitZ,
      stop_z: draft.stopZ,
      lookback_years: draft.lookback,
      position_size: draft.posSize,
    };

    addLog('INFO', `RUN BACKTEST: ${draft.tickerA}/${draft.tickerB} entryZ=${draft.entryZ}`);

    try {
      const res = await fetch(`${API}/api/run-backtest`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      });
      if (!res.ok) {
        const err = await res.json();
        throw new Error(err.detail || `HTTP ${res.status}`);
      }
      const data: ApiResult = await res.json();
      setResult(data);
      setLiveZ(data.zscore.current);
      setApiOnline(true);

      // Convert trades to logs
      if (data.trades.length) {
        const newLogs: LogEntry[] = data.trades.slice(-20).map((t, i) => ({
          id: `trade-${t.ts}-${i}-${Math.random().toString(36).substr(2, 5)}`,
          ts: t.ts,
          type: t.side.toUpperCase().includes('BUY') ? 'BUY' :
                t.side.toUpperCase().includes('SELL') ? 'SELL' : 'INFO',
          msg: `${t.side} ${t.qty} ${t.ticker} @ Rs.${t.price} | comm Rs.${t.comm}`,
        }));
        setLogs(prev => [...newLogs.reverse(), ...prev].slice(0, 80));
      }
      addLog('INFO', `DONE — ${data.n_bars} bars | ${data.backtest.signals} signals | Return ${data.backtest.total_return_pct.toFixed(2)}%`);
    } catch (e: unknown) {
      const msg = e instanceof Error ? e.message : String(e);
      setError(msg);
      addLog('WARN', `API ERROR: ${msg}`);
    } finally {
      setLoading(false);
    }
  };

  const addLog = (type: LogEntry['type'], msg: string) => {
    const uid = `${Date.now()}-${Math.random().toString(36).substr(2, 5)}`;
    setLogs(prev => [{ id: uid, ts: now(), type, msg }, ...prev].slice(0, 80));
  };

  // ── Derived display values ──────────────────────────────────────
  const zColor = liveZ > draft.entryZ ? 'var(--red)' : liveZ < -draft.entryZ ? 'var(--green)' : 'var(--amber)';
  const zSignal = liveZ > draft.entryZ ? 'SHORT SPREAD' : liveZ < -draft.entryZ ? 'LONG SPREAD' : 'FLAT / WAIT';
  const meterPct = Math.max(0, Math.min(100, ((liveZ + 5) / 10) * 100));

  const r = result;

  const fmt = (v: number | undefined, dec = 2, suffix = '') =>
    v !== undefined ? `${v.toFixed(dec)}${suffix}` : '—';
  const fmtRs = (v: number | undefined) =>
    v !== undefined ? `Rs. ${v.toLocaleString('en-IN', { maximumFractionDigits: 0 })}` : '—';
  const colorVal = (v: number | undefined, goodIfPositive = true) => {
    if (v === undefined) return '';
    return (goodIfPositive ? v >= 0 : v <= 0) ? 'c-green' : 'c-red';
  };

  return (
    <div className="shell">

      {/* ── Top Bar ── */}
      <header className="topbar">
        <div className="topbar-brand">QUANT PAIRS TERMINAL</div>
        <div className="topbar-status">
          <a href="/portfolio" style={{color: 'var(--amber)', textDecoration: 'none', fontWeight: 600, marginRight: '16px'}}>→ PHASE 5: PORTFOLIO & COMPLIANCE</a>
          <span>API: <span className={apiOnline ? 'c-green' : 'c-red'}>{apiOnline ? 'ONLINE :8000' : 'OFFLINE — start api/server.py'}</span></span>
          <span className="c-muted">|</span>
          <span className="topbar-clock">{time}</span>
        </div>
      </header>

      {/* ── Settings Strip ── */}
      <div className="settings-strip">
        <div className="settings-group">
          <span className="settings-label">PRESET</span>
          <select className="settings-input" style={{width:140}} value=""
            onChange={e => { const p = PRESETS[e.target.value]; if (p) setDraft(d => ({...d,...p})); }}>
            <option value="">-- pick pair --</option>
            {Object.keys(PRESETS).map(k => <option key={k}>{k}</option>)}
          </select>
        </div>
        <div className="settings-group">
          <span className="settings-label">ASSET A</span>
          <input className="settings-input" value={draft.tickerA}
            onChange={e => setDraft(d => ({...d, tickerA: e.target.value.toUpperCase()}))} />
        </div>
        <div className="settings-group">
          <span className="settings-label">ASSET B</span>
          <input className="settings-input" value={draft.tickerB}
            onChange={e => setDraft(d => ({...d, tickerB: e.target.value.toUpperCase()}))} />
        </div>
        <div className="settings-group">
          <span className="settings-label">ENTRY Z</span>
          <input className="settings-input narrow" type="number" step="0.1" min="0.5" max="5"
            value={draft.entryZ} onChange={e => setDraft(d => ({...d, entryZ: +e.target.value}))} />
        </div>
        <div className="settings-group">
          <span className="settings-label">EXIT Z</span>
          <input className="settings-input narrow" type="number" step="0.1" min="-1" max="2"
            value={draft.exitZ} onChange={e => setDraft(d => ({...d, exitZ: +e.target.value}))} />
        </div>
        <div className="settings-group">
          <span className="settings-label">STOP Z</span>
          <input className="settings-input narrow" type="number" step="0.5" min="2" max="10"
            value={draft.stopZ} onChange={e => setDraft(d => ({...d, stopZ: +e.target.value}))} />
        </div>
        <div className="settings-group">
          <span className="settings-label">LOOKBACK</span>
          <input className="settings-input narrow" type="number" step="1" min="1" max="10"
            value={draft.lookback} onChange={e => setDraft(d => ({...d, lookback: +e.target.value}))} />
          <span className="settings-label">YR</span>
        </div>
        <div className="settings-group">
          <span className="settings-label">POS SZ</span>
          <input className="settings-input narrow" type="number" step="10" min="1"
            value={draft.posSize} onChange={e => setDraft(d => ({...d, posSize: +e.target.value}))} />
          <span className="settings-label">SH</span>
        </div>
        <button className="run-btn" onClick={handleRun} disabled={loading}>
          {loading ? 'RUNNING…' : 'RUN BACKTEST'}
        </button>
      </div>

      {error && (
        <div style={{background:'rgba(255,59,59,0.1)',borderBottom:'1px solid var(--red)',padding:'4px 16px',fontSize:'11px',color:'var(--red)'}}>
          ERROR: {error}
        </div>
      )}

      {/* ── 4-Panel Grid ── */}
      <div className="grid">

        {/* Panel 1 — Z-Score */}
        <div className="panel">
          <div className="panel-head">
            <span className="panel-head-title">SPREAD Z-SCORE — KALMAN FILTERED</span>
            <span className="panel-head-badge">{draft.tickerA} / {draft.tickerB}</span>
          </div>
          <div className="panel-body">
            <div className="zscore-center">
              <div className="zscore-big" style={{color: zColor}}>
                {liveZ >= 0 ? '+' : ''}{liveZ.toFixed(3)}
              </div>
              <div className="zscore-label">
                SIGNAL: <span style={{color: zColor, fontWeight: 700}}>{zSignal}</span>
                {r && <span className="c-muted"> · from real backtest</span>}
              </div>

              <div className="zscore-meter-wrap">
                <div className="zscore-meter">
                  <div className="zscore-track" style={{left: `calc(${meterPct}% - 3px)`}} />
                </div>
                <div className="zscore-ticks">
                  <span>-5.0</span>
                  <span style={{color:'var(--green)'}}>-{draft.entryZ} LONG</span>
                  <span>0</span>
                  <span style={{color:'var(--red)'}}>+{draft.entryZ} SHORT</span>
                  <span>+5.0</span>
                </div>
              </div>

              <div className="zscore-bands">
                <div className="band"><div className="band-val c-green">-{draft.entryZ}</div><div className="band-lbl">ENTRY LONG</div></div>
                <div className="band"><div className="band-val c-amber">{draft.exitZ}</div><div className="band-lbl">EXIT LEVEL</div></div>
                <div className="band"><div className="band-val c-red">+{draft.entryZ}</div><div className="band-lbl">ENTRY SHORT</div></div>
                <div className="band"><div className="band-val c-muted">±{draft.stopZ}</div><div className="band-lbl">STOP LOSS</div></div>
              </div>

              {r && (
                <div style={{marginTop:16,fontSize:11,color:'var(--muted)',textAlign:'center'}}>
                  Kalman β: <span className="c-amber">{r.hedge_ratio.kalman_beta}</span>
                  &nbsp;|&nbsp;OLS β: {r.hedge_ratio.ols_beta}
                  &nbsp;|&nbsp;R²: {r.hedge_ratio.ols_r2}
                </div>
              )}
            </div>
          </div>
        </div>

        {/* Panel 2 — Execution Log */}
        <div className="panel">
          <div className="panel-head">
            <span className="panel-head-title">EXECUTION LOG</span>
            <span className="panel-head-badge">
              {r ? `${r.backtest.signals} SIGNALS · ${r.backtest.orders} ORDERS` : `${logs.length} EVENTS`}
            </span>
          </div>
          <div className="panel-body">
            {logs.map(l => (
              <div key={l.id} className="log-line">
                <span className="log-ts">[{l.ts}]</span>
                <span className={`log-type log-${l.type.toLowerCase()}`}>{l.type}</span>
                <span className="log-msg">{l.msg}</span>
              </div>
            ))}
          </div>
        </div>

        {/* Panel 3 — Cointegration Matrix */}
        <div className="panel">
          <div className="panel-head">
            <span className="panel-head-title">COINTEGRATION MATRIX</span>
            <span className="panel-head-badge">
              {r ? `${r.n_bars} BARS · ${r.date_range.start} → ${r.date_range.end}` : `LOOKBACK: ${draft.lookback}Y`}
            </span>
          </div>
          <div className="panel-body">
            <table className="data-table">
              <thead><tr><th>METRIC</th><th>VALUE</th><th>STATUS</th></tr></thead>
              <tbody>
                <tr><td className="c-muted">Asset A</td><td className="c-cyan">{draft.tickerA}</td><td></td></tr>
                <tr><td className="c-muted">Asset B</td><td className="c-cyan">{draft.tickerB}</td><td></td></tr>
                <tr>
                  <td className="c-muted">EG p-Value</td>
                  <td className={r ? (r.cointegration.cointegrated ? 'c-green' : 'c-red') : ''}>
                    {r ? fmt(r.cointegration.p_value, 6) : '—'}
                  </td>
                  <td className={r ? (r.cointegration.cointegrated ? 'c-green' : 'c-red') : 'c-muted'}>
                    {r ? r.cointegration.verdict : 'NOT RUN'}
                  </td>
                </tr>
                <tr>
                  <td className="c-muted">ADF p-Value</td>
                  <td className={r ? (r.cointegration.adf_pvalue < 0.05 ? 'c-green' : 'c-red') : ''}>
                    {r ? fmt(r.cointegration.adf_pvalue, 6) : '—'}
                  </td>
                  <td className={r ? (r.cointegration.adf_pvalue < 0.05 ? 'c-green' : 'c-red') : 'c-muted'}>
                    {r ? (r.cointegration.adf_pvalue < 0.05 ? 'PASS' : 'FAIL') : '—'}
                  </td>
                </tr>
                <tr><td className="c-muted">OLS Beta (β)</td><td>{r ? fmt(r.hedge_ratio.ols_beta, 4) : '—'}</td><td className="c-muted">Static</td></tr>
                <tr><td className="c-muted">Kalman Beta</td><td className="c-amber">{r ? fmt(r.hedge_ratio.kalman_beta, 4) : '—'}</td><td className="c-muted">Dynamic</td></tr>
                <tr>
                  <td className="c-muted">Beta Range</td>
                  <td className="c-muted" style={{fontSize:11}}>
                    {r ? `[${r.hedge_ratio.beta_range[0]}, ${r.hedge_ratio.beta_range[1]}]` : '—'}
                  </td>
                  <td></td>
                </tr>
                {r?.garch?.current_vol !== undefined && (
                  <>
                    <tr><td className="c-muted">GARCH Sigma</td><td>{fmt(r.garch.current_vol, 4)}</td><td className="c-muted">Conditional vol</td></tr>
                    <tr><td className="c-muted">Mean Sigma</td><td>{fmt(r.garch.mean_vol, 4)}</td><td className="c-muted">Historical avg</td></tr>
                  </>
                )}
                <tr>
                  <td className="c-muted">Signals / Orders</td>
                  <td>{r ? `${r.backtest.signals} / ${r.backtest.orders}` : '—'}</td>
                  <td></td>
                </tr>
              </tbody>
            </table>
          </div>
        </div>

        {/* Panel 4 — Risk Report */}
        <div className="panel">
          <div className="panel-head">
            <span className="panel-head-title">RISK REPORT</span>
            <span className="panel-head-badge">
              {r ? `FRICTION Rs.${r.backtest.total_friction.toLocaleString('en-IN',{maximumFractionDigits:0})}` : `POS: ${draft.posSize} SH`}
            </span>
          </div>
          <div className="panel-body">

            <div className="risk-row"><span className="risk-key">CAPITAL</span><span className="risk-val c-amber">{r ? fmtRs(r.backtest.initial_capital) : 'Rs. 1,000,000'}</span></div>
            <div className="risk-row"><span className="risk-key">FINAL EQUITY</span><span className={`risk-val ${r ? colorVal(r.backtest.total_return_pct) : ''}`}>{r ? fmtRs(r.backtest.final_equity) : '—'}</span></div>
            <div className="risk-row"><span className="risk-key">TOTAL RETURN</span><span className={`risk-val ${r ? colorVal(r.risk.total_return) : ''}`}>{r ? fmt(r.risk.total_return, 2, '%') : '—'}</span></div>
            <div className="risk-row"><span className="risk-key">ANN. RETURN</span><span className={`risk-val ${r ? colorVal(r.risk.ann_return) : ''}`}>{r ? fmt(r.risk.ann_return, 2, '%') : '—'}</span></div>

            <hr className="risk-divider"/>

            <div className="risk-row"><span className="risk-key">SHARPE</span><span className={`risk-val ${r ? colorVal(r.risk.sharpe) : ''}`}>{r ? fmt(r.risk.sharpe, 4) : '—'}</span></div>
            <div className="risk-row"><span className="risk-key">SORTINO</span><span className={`risk-val ${r ? colorVal(r.risk.sortino) : ''}`}>{r ? fmt(r.risk.sortino, 4) : '—'}</span></div>
            <div className="risk-row"><span className="risk-key">CALMAR</span><span className={`risk-val ${r ? colorVal(r.risk.calmar) : ''}`}>{r ? fmt(r.risk.calmar, 4) : '—'}</span></div>
            <div className="risk-row"><span className="risk-key">MAX DRAWDOWN</span><span className="risk-val c-red">{r ? fmt(r.risk.max_drawdown, 2, '%') : '—'}</span></div>

            <hr className="risk-divider"/>

            <div className="risk-row"><span className="risk-key">99% VaR</span><span className="risk-val c-red">{r ? fmt(r.risk.var_99, 2, '%') : '—'}</span></div>
            <div className="risk-row"><span className="risk-key">99% CVaR / ES</span><span className="risk-val c-red">{r ? fmt(r.risk.cvar_99, 2, '%') : '—'}</span></div>
            <div className="risk-row"><span className="risk-key">WORST DAY</span><span className="risk-val c-red">{r ? fmt(r.risk.worst_day, 2, '%') : '—'}</span></div>
            <div className="risk-row"><span className="risk-key">BEST DAY</span><span className="risk-val c-green">{r ? fmt(r.risk.best_day, 2, '%') : '—'}</span></div>

            <hr className="risk-divider"/>

            <div className="risk-row"><span className="risk-key">WIN RATE</span><span className="risk-val">{r ? fmt(r.risk.win_rate, 1, '%') : '—'}</span></div>
            <div className="risk-row"><span className="risk-key">KURTOSIS</span><span className="risk-val">{r ? fmt(r.risk.kurtosis, 4) : '—'}</span></div>
            <div className="risk-row"><span className="risk-key">COMMISSIONS</span><span className="risk-val c-red">{r ? fmtRs(r.backtest.total_commissions) : '—'}</span></div>
            <div className="risk-row"><span className="risk-key">SLIPPAGE</span><span className="risk-val c-red">{r ? fmtRs(r.backtest.total_slippage) : '—'}</span></div>

          </div>
        </div>

      </div>
    </div>
  );
}
