import React from 'react';
import styles from './HsDateCharts.module.css';

/**
 * Charts for the hs-date-1 blog post. Numbers are the hs-date-1 model card's
 * (huggingface.co/hindsight-ai/hs-date-1): held-out sets of ~3,000 questions per
 * language, plus Hindsight's own 834 date tests. Two series only: dateparser in
 * grey, hs-date-1 in the accent, so the new model is the one that stands out.
 */

type Row = {label: string; dp: number; hs: number};

// [language, dateparser right, hs-date-1 right, dateparser made-up, hs-date-1 made-up]
const LANGS: [string, number, number, number, number][] = [
  ['English', 55.9, 98.7, 24.4, 1.1],
  ['Chinese', 66.9, 97.7, 3.1, 0.4],
  ['Chinese (traditional)', 63.4, 96.9, 1.8, 0.6],
  ['Spanish', 50.3, 96.4, 19.6, 0.0],
  ['German', 48.1, 97.9, 18.4, 0.8],
  ['Arabic', 42.2, 94.6, 4.3, 1.1],
  ['Japanese', 47.0, 96.2, 8.9, 1.6],
  ['Korean', 46.4, 97.6, 5.4, 1.6],
  ['Italian', 49.9, 96.5, 10.4, 1.0],
  ['Portuguese', 41.4, 96.7, 18.3, 0.7],
  ['French', 54.2, 95.6, 14.2, 0.9],
  ['Vietnamese', 40.4, 95.0, 11.3, 1.3],
  ['Indonesian', 40.0, 95.5, 21.9, 1.6],
  ['Thai', 43.2, 95.6, 10.0, 1.2],
  ['Hindi', 46.9, 95.2, 16.9, 1.3],
  ['Russian', 53.3, 95.4, 16.9, 1.0],
  ["Hindsight's own tests", 91.0, 98.7, 5.2, 1.5],
];

function Legend() {
  return (
    <div className={styles.legend}>
      <span><i className={styles.swatchDp} /> dateparser</span>
      <span><i className={styles.swatchHs} /> hs-date-1</span>
    </div>
  );
}

function PairedBars({rows, max, unit, title, note}: {rows: Row[]; max: number; unit: string; title: string; note: string}) {
  const fmt = (v: number) => `${v.toFixed(1)}${unit}`;
  return (
    <figure className={styles.chart}>
      <figcaption className={styles.title}>{title}</figcaption>
      <Legend />
      <div className={styles.rows}>
        {rows.map((r) => (
          <div key={r.label} className={styles.row} title={`${r.label}: dateparser ${fmt(r.dp)}, hs-date-1 ${fmt(r.hs)}`}>
            <span className={styles.label}>{r.label}</span>
            <div className={styles.bars}>
              <div className={styles.barLine}>
                <span className={styles.barDp} style={{width: `${(r.dp / max) * 100}%`}} />
                <span className={styles.value}>{fmt(r.dp)}</span>
              </div>
              <div className={styles.barLine}>
                <span className={styles.barHs} style={{width: `${(r.hs / max) * 100}%`}} />
                <span className={styles.valueHs}>{fmt(r.hs)}</span>
              </div>
            </div>
          </div>
        ))}
      </div>
      <p className={styles.note}>{note}</p>
    </figure>
  );
}

export function AccuracyChart() {
  return (
    <PairedBars
      title="Questions with every date range exactly right"
      rows={LANGS.map(([label, dp, hs]) => ({label, dp, hs}))}
      max={100}
      unit="%"
      note="About 3,000 held-out questions per language, every kind of date. The last row is Hindsight's 834 date tests, written for dateparser."
    />
  );
}

export function MadeUpDatesChart() {
  return (
    <PairedBars
      title="Questions with no date that got one anyway (lower is better)"
      rows={LANGS.map(([label, , , dp, hs]) => ({label, dp, hs}))}
      max={25}
      unit="%"
      note={'"She may have been right" searching May is one of these.'}
    />
  );
}

export function HeadlineStats() {
  const stats = [
    {big: '98.7%', small: 'right on everyday English questions', was: 'dateparser: 55.9%'},
    {big: '1.1%', small: 'made-up dates in English', was: 'dateparser: 24.4%'},
    {big: '16', small: 'languages, ~3,000 test questions each', was: 'dateparser: English-first, rules per language'},
    {big: '~1 ms', small: 'per question, on one CPU thread', was: 'dateparser: up to 57 ms (p95)'},
  ];
  return (
    <div className={styles.stats}>
      {stats.map((s) => (
        <div key={s.big} className={styles.stat}>
          <div className={styles.statBig}>{s.big}</div>
          <div className={styles.statSmall}>{s.small}</div>
          <div className={styles.statWas}>{s.was}</div>
        </div>
      ))}
    </div>
  );
}

export function SpeedChart() {
  const rows = [
    {label: 'dateparser', ms: 57, text: 'up to 57 ms'},
    {label: 'hs-date-1', ms: 1.5, text: '1.5 ms'},
  ];
  return (
    <figure className={styles.chart}>
      <figcaption className={styles.title}>Slowest 5% of questions (p95)</figcaption>
      <div className={styles.rows}>
        {rows.map((r) => (
          <div key={r.label} className={styles.row} title={`${r.label}: ${r.text}`}>
            <span className={styles.label}>{r.label}</span>
            <div className={styles.barLine}>
              <span className={r.label === 'hs-date-1' ? styles.barHs : styles.barDp} style={{width: `${(r.ms / 57) * 100}%`}} />
              <span className={r.label === 'hs-date-1' ? styles.valueHs : styles.value}>{r.text}</span>
            </div>
          </div>
        ))}
      </div>
      <p className={styles.note}>dateparser's time swings with the question: 0.1 to 16 ms typical. hs-date-1 takes about 1 ms for any question.</p>
    </figure>
  );
}

export function MeaningFlow() {
  const examples = [
    {q: 'what did I decide last week', code: 'week -1', dates: 'Nov 9 – 15'},
    {q: '三天前 (three days ago)', code: 'day -3', dates: 'Nov 15'},
    {q: 'the 3rd of last month', code: 'month -1 day 3', dates: 'Oct 3'},
    {q: 'what is my wifi password', code: 'none', dates: 'no date'},
  ];
  return (
    <figure className={styles.chart}>
      <div className={styles.flowHead}>
        <span>Question</span>
        <span>hs-date-1 writes the meaning</span>
        <span>Plain code does the calendar</span>
      </div>
      {examples.map((e) => (
        <div key={e.code} className={styles.flowRow}>
          <span className={styles.flowQ}>{e.q}</span>
          <code className={styles.flowCode}>{e.code}</code>
          <span className={styles.flowDates}>{e.dates}</span>
        </div>
      ))}
      <p className={styles.note}>Asked on Wednesday 18 November 2026. The model learns language; the calendar math is never its job.</p>
    </figure>
  );
}

export function TrainingRecipe() {
  const steps = [
    {big: '940k', small: 'checked questions, 16 languages'},
    {big: '20', small: 'passes from scratch, ~6 h on a laptop'},
    {big: '3', small: 'fine-tunes on Chinese gaps'},
    {big: '6.4M → 4.8M', small: 'weights after pruning'},
    {big: '9.7 MB', small: 'final file, runs on numpy'},
  ];
  return (
    <div className={styles.recipe}>
      {steps.map((s) => (
        <div key={s.big} className={styles.step}>
          <div className={styles.statBig}>{s.big}</div>
          <div className={styles.statSmall}>{s.small}</div>
        </div>
      ))}
    </div>
  );
}
