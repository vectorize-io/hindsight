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

/** The network left to right, on a real question. Bytes, shapes and the code were checked against hs-date-1. */
export function ArchitectureDiagram() {
  const bytes = 'e4 b8 8a e4 b8 aa e6 9c 88 20 e4 bc 9a e8 ae ae'.split(' ');
  const chips = ['4.8M weights', '9.7 MB in FP16', '~1 ms per question', '1 CPU thread · numpy only', 'no GPU · no LLM call'];
  return (
    <figure className={`${styles.chart} ${styles.archCard}`}>
      <figcaption className={styles.archTitle}>
        The model: <span>tiny</span> on purpose
      </figcaption>
      <p className={styles.archSub}>A byte-level encoder-decoder transformer. It reads raw UTF-8 bytes, so any script works with no vocabulary per language.</p>
      <div className={styles.archRow}>
        <div className={styles.archCol}>
          <div className={styles.archArt}>
            <div className={styles.byteGrid}>
              {bytes.map((b, i) => (
                <span key={i}>{b}</span>
              ))}
            </div>
          </div>
          <strong>上个月 会议</strong>
          <span>16 bytes, read as they are</span>
        </div>
        <i className={styles.archArrow} aria-hidden />
        <div className={styles.archCol}>
          <div className={styles.archArt}>
            <div className={styles.convBars}>
              {[0, 1, 2, 3].map((i) => (
                <span key={i} />
              ))}
            </div>
          </div>
          <strong>2 convolutions</strong>
          <span>4× shorter: 16 → 4 positions</span>
        </div>
        <i className={styles.archArrow} aria-hidden />
        <div className={styles.archCol}>
          <div className={styles.archArt}>
            <div className={styles.encStack}>
              {[0, 1, 2, 3, 4, 5].map((i) => (
                <span key={i} />
              ))}
            </div>
          </div>
          <strong>6 encoder layers</strong>
          <span>256 wide · 4 attention heads</span>
        </div>
        <i className={styles.archArrow} aria-hidden />
        <div className={styles.archCol}>
          <div className={styles.archArt}>
            <div className={styles.decBlock} />
          </div>
          <strong>1 decoder layer</strong>
          <span>writes the code, word by word</span>
        </div>
        <i className={styles.archArrow} aria-hidden />
        <div className={styles.archCol}>
          <div className={styles.archArt}>
            <code className={styles.codeOut}>month -1</code>
          </div>
          <strong>the meaning code</strong>
          <span>then calendar code → Oct 1 – 31</span>
        </div>
      </div>
      <div className={styles.archChips}>
        {chips.map((c) => (
          <span key={c}>{c}</span>
        ))}
      </div>
    </figure>
  );
}

/** Where the 4.83M weights of the released file live (counted from the shipped weights). */
export function WeightBudget() {
  const parts = [
    {name: 'Encoder layers', n: 3_002_055},
    {name: 'Decoder layer', n: 1_053_440},
    {name: 'Convolutions', n: 410_112},
    {name: 'Word table (in and out)', n: 325_376},
    {name: 'Embeddings, positions, norms', n: 40_516},
  ];
  const total = parts.reduce((s, p) => s + p.n, 0);
  return (
    <figure className={styles.chart}>
      <figcaption className={styles.title}>Where the 4.83 million weights live</figcaption>
      <div className={styles.stack}>
        {parts.map((p, i) => (
          <span key={p.name} className={styles.stackPart} style={{flexGrow: p.n, opacity: 1 - i * 0.17}} title={`${p.name}: ${p.n.toLocaleString('en-US')} (${((p.n / total) * 100).toFixed(1)}%)`} />
        ))}
      </div>
      <div className={styles.stackLegend}>
        {parts.map((p, i) => (
          <span key={p.name}>
            <i style={{opacity: 1 - i * 0.17}} /> {p.name} <b>{((p.n / total) * 100).toFixed(1)}%</b>
          </span>
        ))}
      </div>
      <p className={styles.note}>Most of the model reads; very little writes. The output is at most 24 words from a fixed list, so one decoder layer is enough.</p>
    </figure>
  );
}

/** Meaning first, words second: how each training row is made and checked. */
export function DataPipeline() {
  const steps = [
    {n: '1', title: 'Pick a meaning', text: 'Code draws a random meaning code and writes it out in plain English: "the week before last".'},
    {n: '2', title: 'An LLM writes the question', text: 'Gemma 4 writes it in one of 16 languages, mixing 31 topics, 12 writing styles and 12 personas.'},
    {n: '3', title: 'Read it back', text: 'A second call reads the question cold. Kept only if its dates match the meaning we asked for.'},
    {n: '4', title: 'Second opinion on "no date"', text: 'No-date rows the model dates are re-read: real traps stay, wrong labels are fixed, disagreements are dropped.'},
    {n: '5', title: 'Clean', text: 'Drop anything in a test set; apply the label conventions ("last Monday" = the latest Monday).'},
  ];
  return (
    <figure className={styles.chart}>
      <figcaption className={styles.title}>How each of the 940,000 training questions was made</figcaption>
      <ol className={styles.pipe}>
        {steps.map((s) => (
          <li key={s.n} className={styles.pipeStep}>
            <span className={styles.pipeNum}>{s.n}</span>
            <strong>{s.title}</strong>
            <span>{s.text}</span>
          </li>
        ))}
      </ol>
      <div className={styles.loop}>
        <span className={styles.loopIcon} aria-hidden>↻</span>
        <span><strong>Then, again and again:</strong> run the model on a fresh pool of questions, keep the ones it gets wrong, and train on them. Those hard examples count 3 times in the mix.</span>
      </div>
    </figure>
  );
}

/** How often each augmentation fires on a training row (training/model/model.py). */
export function AugmentChart() {
  const rows = [
    {label: 'New numbers in question and code', p: 50, ex: '"3 weeks ago" → "11 weeks ago", week -3 → week -11', only: 'dated'},
    {label: 'At least one typo', p: 50, ex: '"yesterady"'},
    {label: 'Typo inside a month name', p: 35, ex: '"febuary", "janary"', only: 'dated'},
    {label: 'all lowercase', p: 30, ex: '"what did i do last tuesday"'},
    {label: 'Short forms', p: 30, ex: '"last 3 wks", "yday"', only: 'dated'},
    {label: 'Accents removed', p: 10, ex: '"días" → "dias"'},
    {label: 'Unrelated text around it', p: 8, ex: 'a no-date sentence before or after'},
    {label: 'ALL CAPS', p: 5, ex: '"WHAT DID I DO LAST WEEK"'},
    {label: 'Two questions joined', p: 5, ex: 'two ranges in one code', only: 'dated'},
  ];
  return (
    <figure className={styles.chart}>
      <figcaption className={styles.title}>How often each trick changes a training question</figcaption>
      <div className={styles.rows}>
        {rows.map((r) => (
          <div key={r.label} className={styles.augRow} title={`${r.label}: ${r.p}%${r.only ? ' of dated questions' : ''}. ${r.ex}`}>
            <span className={styles.label}>{r.label}</span>
            <span className={styles.augTrack}>
              <span className={styles.barHs} style={{width: `${r.p * 2}%`}} />
            </span>
            <span className={styles.augText}>
              <b>{r.p}%</b>{r.only ? ' of dated' : ''}
              <em className={styles.ex}>{r.ex}</em>
            </span>
          </div>
        ))}
      </div>
      <p className={styles.note}>Every pass over the data sees a different version of every question, at no extra LLM cost. Digits are never typo'd: that would change the answer.</p>
    </figure>
  );
}

/** The training settings, as a spec sheet. */
export function HyperParams() {
  const specs = [
    ['Optimizer', 'AdamW, β 0.9 / 0.98, weight decay 0.01'],
    ['Learning rate', '1e-3, warm-up then cosine decay to 0'],
    ['Batch', '128 questions, grouped by length'],
    ['Loss', 'Cross-entropy, label smoothing 0.05'],
    ['Gradient clip', '1.0'],
    ['From scratch', '20 passes, ~6 h on an M-series Mac'],
    ['Fine-tune', '3 passes at 3e-4, ~1 h'],
    ['Data mix', 'LLM base ×1 · new + templates ×2 · month-ends, counts, hard examples ×3'],
  ];
  return (
    <figure className={styles.chart}>
      <figcaption className={styles.title}>Training settings</figcaption>
      <dl className={styles.spec}>
        {specs.map(([k, v]) => (
          <React.Fragment key={k}>
            <dt>{k}</dt>
            <dd>{v}</dd>
          </React.Fragment>
        ))}
      </dl>
    </figure>
  );
}

/** Feed-forward units kept per encoder layer after pruning (counted from the shipped weights). */
export function PruneChart() {
  const kept = [1016, 364, 296, 330, 334, 419];
  return (
    <figure className={styles.chart}>
      <figcaption className={styles.title}>Feed-forward units kept per encoder layer, of 1,024</figcaption>
      <div className={styles.rows}>
        {kept.map((k, i) => (
          <div key={i} className={styles.row} title={`Layer ${i + 1}: kept ${k} of 1,024 (${((k / 1024) * 100).toFixed(0)}%)`}>
            <span className={styles.label}>Layer {i + 1}</span>
            <div className={styles.barLine}>
              <span className={styles.prunedTrack}>
                <span className={styles.barHs} style={{width: `${(k / 1024) * 100}%`}} />
              </span>
              <span className={styles.valueHs}>{k}</span>
            </div>
          </div>
        ))}
      </div>
      <p className={styles.note}>A unit that stays at zero for all 80,000 sample questions adds nothing, so it goes. The first layer uses almost all of its units; the rest use about a third. 6.4M weights became 4.8M. An answer can only change if a question would switch a dropped unit on, so every set is scored again after pruning.</p>
    </figure>
  );
}

/** Two ways to combine runs, and why only one works. */
export function SoupCompare() {
  return (
    <div className={styles.compare}>
      <div className={styles.compareCard}>
        <div className={styles.compareTag}>Works</div>
        <strong>Average fine-tunes of one model</strong>
        <span>Fine-tune the same model 2 to 3 times with a different data order, then average the weights. They stay close together, so the average is better than each one.</span>
      </div>
      <div className={`${styles.compareCard} ${styles.compareBad}`}>
        <div className={styles.compareTag}>Breaks</div>
        <strong>Average runs trained from scratch</strong>
        <span>Even from the same starting weights, they end up far apart. Averaging three of them broke 387 of Hindsight's 451 date tests.</span>
      </div>
    </div>
  );
}

/** The confidence cut-off as a formula card. */
export function CutoffFormula() {
  return (
    <figure className={styles.chart}>
      <figcaption className={styles.title}>Picking the confidence cut-off</figcaption>
      <div className={styles.formula}>
        score = <b>exact</b> − 3 × <b>made-up date rate</b>
      </div>
      <p className={styles.note}>
        Confidence = the probability of the least sure word in the code. We tried cut-offs from 0.0 to 0.8 on a separate tuning set (never the test sets) and 0.5 scored best. Made-up dates count 3 times because a wrong window hides the right memories, while a missing one just searches everything.
      </p>
    </figure>
  );
}
