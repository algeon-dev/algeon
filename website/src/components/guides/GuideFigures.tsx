import type {CSSProperties, ReactElement, ReactNode} from 'react';

import audience from '@site/static/data/merrec-scale-audience-funnel.json';
import charging from '@site/static/data/amazon-review-followup.json';
import reviews from '@site/static/data/amazon-reviews-capture.json';
import temporal from '@site/static/data/ember2024-full-temporal-capture.json';
import citations from '@site/src/components/graph/attentionEgo';
import {GROUP_COLORS} from '@site/src/components/graph/groupColors';

import styles from './styles.module.css';

// Each figure draws the saved result behind the first question listed beside
// it, so a recapture updates this page together with the case study.

// A fixed locale keeps server-rendered and hydrated text identical.
const integer = new Intl.NumberFormat('en-US');

function Figure({title, children}: {title: ReactNode; children: ReactNode}): ReactElement {
  return (
    <figure className={styles.figure}>
      <figcaption>{title}</figcaption>
      {children}
    </figure>
  );
}

type Bar = {label: string; value: number; highlight?: boolean};

function Bars({bars, max}: {bars: Bar[]; max: number}): ReactElement {
  return (
    <div className={styles.bars}>
      {bars.map(({label, value, highlight}) => (
        <div key={label} className={highlight ? styles.highlight : undefined}>
          <span>{label}</span>
          <strong>{integer.format(value)}</strong>
          <i aria-hidden="true" style={{'--share': `${(100 * value) / max}%`} as CSSProperties} />
        </div>
      ))}
    </div>
  );
}

export function AudienceFigure(): ReactElement {
  const buyers = (stage: number) =>
    audience.records.find(row => row.stage === stage)!.pokemon_buyers_sep_oct;
  const bars = [
    {label: 'Model alone', value: buyers(6)},
    {label: 'Prior views + model', value: buyers(7)},
    {label: 'Graph + vector + model', value: buyers(8), highlight: true},
  ];
  return (
    <Figure title="Later Pokémon buyers per 5,000 shoppers">
      <Bars bars={bars} max={Math.max(...bars.map(bar => bar.value))} />
    </Figure>
  );
}

export function ClassifierFigure(): ReactElement {
  const errors = [
    {title: 'Benign files flagged', field: 'false_positive'},
    {title: 'Malicious files missed', field: 'false_negative'},
  ] as const;
  const max = Math.max(
    ...temporal.records.flatMap(row => [row.false_positive, row.false_negative]),
  );
  return (
    <div>
      {errors.map(({title, field}) => (
        <Figure key={field} title={title}>
          <Bars
            max={max}
            bars={temporal.records.map(row => ({
              label: row.model === 'logistic' ? 'Logistic regression' : 'Random forest',
              value: row[field],
              highlight: row.model === 'random_forest',
            }))}
          />
        </Figure>
      ))}
    </div>
  );
}

const SLOPE = {width: 368, height: 168, left: 54, right: 314, top: 14, bottom: 140, max: 60};

export function ReviewShiftFigure(): ReactElement {
  const group = reviews.queries.headphone_emerging.illustrated_rows[0];
  const mentions = charging.charging.rows.map(
    row => (100 * row.charging_mentions) / row.low_rating_reviews,
  );
  const series = [
    {label: 'Mention “charg”', values: mentions},
    {label: 'In one review cluster (sampled)', values: [group.share2021_pct, group.share2022_pct], highlight: true},
  ];
  const y = (value: number) =>
    SLOPE.bottom - ((SLOPE.bottom - SLOPE.top) * value) / SLOPE.max;
  const percent = (value: number) => `${value.toFixed(1)}%`;
  const summary = series
    .map(({label, values}) => `${label}: ${percent(values[0])} in 2021, ${percent(values[1])} in 2022`)
    .join('. ');
  return (
    <Figure title="Share of low-rating NanoPods reviews">
      <svg
        className={styles.slope}
        viewBox={`0 0 ${SLOPE.width} ${SLOPE.height}`}
        role="img"
        aria-label={summary}>
        {[SLOPE.left, SLOPE.right].map((x, index) => (
          <g key={x}>
            <line className={styles.axis} x1={x} x2={x} y1={SLOPE.top} y2={SLOPE.bottom} />
            <text x={x} y={SLOPE.height - 8} textAnchor="middle">{2021 + index}</text>
          </g>
        ))}
        {series.map(({label, values: [before, after], highlight}) => {
          const middle = (SLOPE.left + SLOPE.right) / 2;
          const angle = (Math.atan2(y(after) - y(before), SLOPE.right - SLOPE.left) * 180) / Math.PI;
          return (
            <g key={label} className={highlight ? styles.highlight : undefined}>
              <line className={styles.trend} x1={SLOPE.left} x2={SLOPE.right} y1={y(before)} y2={y(after)} />
              <circle cx={SLOPE.left} cy={y(before)} r={4} />
              <circle cx={SLOPE.right} cy={y(after)} r={4} />
              <text
                x={middle}
                y={(y(before) + y(after)) / 2 - 8}
                textAnchor="middle"
                transform={`rotate(${angle.toFixed(2)} ${middle} ${((y(before) + y(after)) / 2).toFixed(2)})`}>
                {label}
              </text>
              <text className={styles.value} x={SLOPE.left - 9} y={y(before) + 4} textAnchor="end">{percent(before)}</text>
              <text className={styles.value} x={SLOPE.right + 9} y={y(after) + 4}>{percent(after)}</text>
            </g>
          );
        })}
      </svg>
    </Figure>
  );
}

const nodes = new Map(citations.nodes.map(node => [node.id, node]));
const maxDegree = Math.max(...citations.nodes.map(node => node.degree));
const bounds = (() => {
  const pad = 3;
  const xs = citations.nodes.map(node => node.x);
  const ys = citations.nodes.map(node => -node.y);
  const left = Math.min(...xs) - pad;
  const top = Math.min(...ys) - pad;
  return [left, top, Math.max(...xs) + pad - left, Math.max(...ys) + pad - top]
    .map(value => value.toFixed(1))
    .join(' ');
})();
const edgePath = citations.edges
  .map(([from, to]) => [nodes.get(from)!, nodes.get(to)!])
  .map(([from, to]) => `M${from.x} ${-from.y}L${to.x} ${-to.y}`)
  .join('');

export function CitationFigure(): ReactElement {
  return (
    <Figure title={<>Papers around <em>Attention Is All You Need</em>, colored by community</>}>
      <svg
        className={styles.graph}
        viewBox={bounds}
        role="img"
        aria-label={`Citation graph of ${citations.nodes.length} papers and ${citations.edges.length} citations, colored by community.`}>
        <path d={edgePath} />
        {citations.nodes.map(node => {
          const {light, dark} = GROUP_COLORS[node.group] ?? GROUP_COLORS.Other;
          return (
            <circle
              key={node.id}
              cx={node.x}
              cy={-node.y}
              r={(0.8 + 3 * Math.sqrt(node.degree / maxDegree)).toFixed(2)}
              style={{'--light': light, '--dark': dark} as CSSProperties}
            />
          );
        })}
      </svg>
    </Figure>
  );
}
