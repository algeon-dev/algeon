import {useWindowSize} from '@docusaurus/theme-common';
import clsx from 'clsx';
import React, {useState} from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  LabelList,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import Tabs from '@theme/Tabs';
import TabItem from '@theme/TabItem';
import type {TpchBenchmarkRow, TpchMemoryLimit} from '@site/src/data/tpchBenchmark';
import {
  bytesPerGiB,
  formatGiB,
  formatNumber,
  geometricMeanSpeedup,
  tooltipContentStyle,
  tooltipCursorStyle,
} from './benchmarkChartUtils';
import styles from './benchmarks.module.css';
import ui from './RelationalBenchmark.module.css';

const colorCpu = '#0071C5';
const colorGpu = '#76B900';
const colorSpeedup = '#10b981';
const colorMemory = '#6366f1';
const colorMemoryLimited = '#f59e0b';

type ComparedRow = Pick<TpchBenchmarkRow,
  'queryId' | 'cpuMs' | 'gpuMs' | 'speedup' | 'cpuPlanningMs' | 'gpuPlanningMs' | 'peakGpuMemoryBytes' | 'rowGroupsSelected'>;

// The CPU fields are null when the query reached the memory or time limit of the CPU path.
type CpuField = 'cpuMs' | 'speedup' | 'cpuPlanningMs';
type Row = Omit<ComparedRow, CpuField> & {readonly [K in CpuField]: number | null} & {readonly cpuFailureCode?: string | null};

type Dataset = {
  readonly id: string;
  readonly label: string;
  readonly pageCache: {readonly residentFractionBefore: number; readonly residentFractionAfter: number};
  readonly summary: {
    readonly cpuTotalMs: number;
    readonly gpuTotalMs: number;
    readonly speedup: number;
    readonly cpuPlanningShare: number;
    readonly gpuPlanningShare: number;
    readonly maxPeakGpuMemoryBytes: number;
  };
  readonly rows: readonly Row[];
  readonly memoryLimits: readonly TpchMemoryLimit[];
};

type Config = {readonly warmups: number; readonly iterations: number; readonly cpuMemoryLimitBytes?: number; readonly queryTimeoutSeconds?: number};

// The data files of the TPC-H and TPC-DS generators.
type Benchmark = {readonly config: Config; readonly datasets: readonly Dataset[]};

type ViewState<T> = [T, (value: T) => void];
type MemoryRuns = {
  limits: readonly TpchMemoryLimit[];
  smallest: TpchMemoryLimit;
};

function isCompared(row: Row): row is ComparedRow {
  return row.cpuMs != null;
}

function timedOut(row: Row): boolean {
  return row.cpuFailureCode === 'query_timeout';
}

function cpuTime(row: Row): string {
  if (isCompared(row)) {
    return formatMs(row.cpuMs);
  }
  return timedOut(row) ? 'Timeout' : 'Over limit';
}

function formatMs(value: number): string {
  return Math.abs(value) >= 1000 ? `${(value / 1000).toFixed(2)}s` : `${value.toFixed(0)}ms`;
}

function ratio(value: number): string {
  return `${value.toFixed(2)}×`;
}

function percent(value: number): string {
  return `${(value * 100).toFixed(value < 0.001 ? 2 : 1)}%`;
}

function limitLabel(limit: TpchMemoryLimit): string {
  return `${limit.limitBytes / bytesPerGiB} GiB`;
}

function Toggle({label, options, state: [second, onChange]}: {
  label: string;
  options: [string, string];
  state: ViewState<boolean>;
}): React.ReactElement {
  return (
    <div className={ui.toggle} role="group" aria-label={label}>
      {options.map((option, i) => (
        <button key={option} type="button" aria-pressed={i === Number(second)} onClick={() => onChange(i === 1)}>
          {option}
        </button>
      ))}
    </div>
  );
}

function Series({color, children}: {color: string; children: React.ReactNode}): React.ReactElement {
  return <span className={ui.series}><i style={{backgroundColor: color}} />{children}</span>;
}

function QueryChart({label, data, tooltip, children}: {
  label: string;
  data: readonly {queryId: string}[];
  tooltip: (index: number) => React.ReactNode;
  children: React.ReactNode;
}): React.ReactElement {
  // Room for a pair of bars and a label per query; 46rem is the minimum in the stylesheet.
  const trackRem = data.length * 1.75;
  return (
    <div className={ui.plot}>
      <div className={clsx(styles.chartScroll, 'thin-scrollbar')} role="region" aria-label={label} tabIndex={0}>
        <div className={clsx(styles.chart, styles.chartScrollTrack, ui.track)} style={{width: `max(100%, ${trackRem}rem)`}}>
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={data} margin={{top: 22, right: 14, left: 0, bottom: 0}} barGap={3}>
              <CartesianGrid vertical={false} strokeDasharray="3 3" stroke="var(--ifm-color-emphasis-300)" />
              <XAxis dataKey="queryId" tick={{fontSize: 12}} interval={0} tickLine={false} tickMargin={9} />
              <Tooltip
                isAnimationActive={false}
                cursor={tooltipCursorStyle}
                content={({active, activeIndex}) => {
                  const index = Number(activeIndex);
                  return active && data[index] ? (
                    <div className={ui.tooltip} style={tooltipContentStyle} role="status">
                      <strong>{data[index].queryId}</strong>
                      {tooltip(index)}
                    </div>
                  ) : null;
                }}
              />
              {children}
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>
      <div className={clsx(ui.scrollHint, trackRem > 46 && ui.alwaysScrolls)}>Scroll horizontally to see all {data.length} queries.</div>
    </div>
  );
}

function Times({row}: {row: Row}): React.ReactElement {
  return (
    <>
      <Series color={colorCpu}>CPU</Series><b>{cpuTime(row)}</b>
      <Series color={colorGpu}>GPU</Series><b>{formatMs(row.gpuMs)}</b>
      {isCompared(row) && (
        <>
          <span>Speedup</span><b>{ratio(row.speedup)}</b>
          <span>Time saved</span><b>{formatMs(row.cpuMs - row.gpuMs)}</b>
        </>
      )}
    </>
  );
}

function Runtime({dataset, config, scale}: {dataset: Dataset; config: Config; scale: ViewState<boolean>}): React.ReactElement {
  const [log] = scale;
  const {rows, pageCache} = dataset;
  const times = rows.flatMap((row) => row.cpuMs == null ? [row.gpuMs] : [row.cpuMs, row.gpuMs]);
  const max = Math.max(...times);
  const step = max > 100000 ? 25000 : max > 10000 ? 5000 : 1000;
  const upper = Math.ceil(max / step) * step;
  // Log scales require a positive baseline below the shortest measured time.
  const lower = 10 ** Math.floor(Math.log10(Math.min(...times) / 2));
  return (
    <>
      <div className={ui.toolbar}>
        <div className={ui.key}><Series color={colorCpu}>CPU</Series><Series color={colorGpu}>GPU</Series></div>
        <Toggle label="Time scale" options={['Linear', 'Log']} state={scale} />
      </div>
      <QueryChart label="Median CPU and GPU time including planning" data={rows} tooltip={(i) => <Times row={rows[i]} />}>
        <YAxis
          width={56} tick={{fontSize: 12}} tickLine={false} axisLine={false}
          scale={log ? 'log' : 'linear'} domain={[log ? lower : 0, upper]}
          ticks={log ? undefined : Array.from({length: upper / step + 1}, (_, i) => i * step)}
          tickFormatter={(ms) => ms < 1000 && ms > 0 ? `${ms}ms` : `${ms / 1000}s`}
        />
        <Bar dataKey="cpuMs" name="CPU" fill={colorCpu} isAnimationActive={false} />
        <Bar dataKey="gpuMs" name="GPU" fill={colorGpu} isAnimationActive={false} />
      </QueryChart>
      <details className={ui.details}>
        <summary>Measurement details</summary>
        Median of {config.iterations} measured iterations after {config.warmups} warm-up, including SQL planning and execution.
        The OS page cache held {percent(pageCache.residentFractionBefore)} of the Parquet bytes before the first query
        and {percent(pageCache.residentFractionAfter)} after the last. The GPU cache was disabled.
      </details>
    </>
  );
}

function Speedup({dataset, order}: {dataset: Dataset; order: ViewState<boolean>}): React.ReactElement {
  const [ranked] = order;
  const rows = dataset.rows.filter(isCompared);
  const mean = geometricMeanSpeedup(rows);
  const sorted = [...rows].sort((a, b) => b.speedup - a.speedup);
  const data = ranked ? sorted : rows;
  const highest = sorted[0];
  const lowest = sorted[sorted.length - 1];
  return (
    <>
      <div className={ui.toolbar}>
        <div className={ui.key}>
          <span className={ui.total}>Geometric mean <b>{ratio(mean)}</b></span>
          <span className={ui.parity}>Equal time <b>1×</b></span>
        </div>
        <Toggle label="Speedup order" options={['Query order', 'Highest speedup']} state={order} />
      </div>
      <QueryChart label="CPU time divided by GPU time" data={data} tooltip={(i) => <Times row={data[i]} />}>
        <YAxis width={42} tick={{fontSize: 12}} tickLine={false} axisLine={false} tickFormatter={(n) => `${n}×`} />
        <Bar dataKey="speedup" fill={colorSpeedup} isAnimationActive={false}>
          <LabelList
            dataKey={(row: ComparedRow) =>
              row.queryId === highest.queryId || row.queryId === lowest.queryId ? ratio(row.speedup) : ''}
            position="top" fontSize={12} fontWeight={600} fill="var(--ifm-heading-color)"
          />
        </Bar>
        <ReferenceLine y={1} stroke="var(--ifm-font-color-base)" />
        <ReferenceLine y={mean} stroke="var(--ifm-color-primary)" strokeDasharray="6 4" strokeWidth={2} />
      </QueryChart>
      <div className={ui.key}>
        <span>Highest <b>{highest.queryId} · {ratio(highest.speedup)}</b></span>
        <span>Lowest <b>{lowest.queryId} · {ratio(lowest.speedup)}</b></span>
        <span>GPU faster on <b>{rows.filter((row) => row.speedup > 1).length}/{rows.length}</b> queries</span>
      </div>
    </>
  );
}

function MemoryPressure({limits, smallest, unit}: MemoryRuns & {unit: ViewState<boolean>}): React.ReactElement {
  const [utilization] = unit;
  const series = [
    {limit: limits[0], color: colorMemory},
    ...(smallest === limits[0] ? [] : [{limit: smallest, color: colorMemoryLimited}]),
  ];
  const data = limits[0].rows.map(({queryId}, i) => ({
    queryId,
    ...Object.fromEntries(series.map(({limit}) => {
      // Both series include only runs that completed every query.
      const peak = limit.rows[i].peakGpuMemoryBytes!;
      return [limitLabel(limit), utilization ? 100 * peak / limit.limitBytes : peak / bytesPerGiB];
    })),
  }));
  return (
    <>
      <div className={ui.toolbar}>
        <div className={ui.key}>
          {series.map(({limit, color}) => (
            <Series key={limit.limitBytes} color={color}>{limitLabel(limit)} limit</Series>
          ))}
        </div>
        <Toggle label="GPU memory" options={['Peak (GiB)', 'Limit used (%)']} state={unit} />
      </div>
      <QueryChart label="Peak GPU allocation by memory limit" data={data} tooltip={(i) =>
        series.map(({limit, color}) => {
          const peak = limit.rows[i].peakGpuMemoryBytes!;
          return (
            <React.Fragment key={limit.limitBytes}>
              <Series color={color}>{limitLabel(limit)}</Series>
              <b>{(peak / bytesPerGiB).toFixed(2)} GiB ({percent(peak / limit.limitBytes)})</b>
            </React.Fragment>
          );
        })
      }>
        <YAxis
          width={48} tick={{fontSize: 12}} tickLine={false} axisLine={false}
          domain={utilization ? [0, 100] : [0, 'auto']}
          tickFormatter={(n) => utilization ? `${n}%` : String(n)}
        />
        {series.map(({limit, color}) => (
          <Bar key={limit.limitBytes} dataKey={limitLabel(limit)} fill={color} isAnimationActive={false} />
        ))}
        {utilization && <ReferenceLine y={100} stroke="var(--ifm-color-primary)" strokeDasharray="6 4" />}
      </QueryChart>
      <p className={styles.chartCaption}>
        Peak GPU allocation in separate memory-limit runs. <b>{limitLabel(smallest)}</b> was the smallest tested
        limit at which all {data.length} queries completed.
      </p>
    </>
  );
}

function MemoryLimitTable({limits, smallest}: MemoryRuns): React.ReactElement {
  // The benchmark driver only accepts over-limit failures below the baseline.
  const baseline = limits[0];
  const baselineMs = baseline.gpuTotalMs!;
  return (
    <>
      <p className={styles.chartCaption}>
        In separate memory-limit runs, all {baseline.rows.length} queries completed at <b>{limitLabel(smallest)}</b>,
        the smallest tested limit with a full run. Total GPU time was <b>{ratio(smallest.gpuTotalMs! / baselineMs)}</b> the
        time at {limitLabel(baseline)}.
      </p>
      <div className={ui.key}>
        <span>GPU time vs. {limitLabel(baseline)} per query</span>
        <span className={ui.scale}>≤0.5× <i /> 1× <i /> ≥1.5×</span>
        <span className={ui.failure}>Over limit</span>
      </div>
      <div className={clsx(ui.tablePanel, 'thin-scrollbar')} role="region" aria-label="GPU times by memory limit" tabIndex={0}>
        <table className={clsx(styles.resultsTable, ui.table)}>
          <thead>
            <tr>
              <th scope="col">Limit</th>
              {limits.map((limit) => <th key={limit.limitBytes} scope="col">{limitLabel(limit)}</th>)}
            </tr>
          </thead>
          <tbody>
            <tr>
              <th scope="row">Completed</th>
              {limits.map((limit) => <td key={limit.limitBytes}>{limit.completedCount}/{baseline.rows.length}</td>)}
            </tr>
            <tr>
              <th scope="row">Total</th>
              {limits.map((limit) => (
                <td key={limit.limitBytes}>{limit.gpuTotalMs == null ? '–' : formatMs(limit.gpuTotalMs)}</td>
              ))}
            </tr>
            <tr>
              <th scope="row">vs. {limitLabel(baseline)}</th>
              {limits.map((limit) => (
                <td key={limit.limitBytes}>{limit.gpuTotalMs == null ? '–' : ratio(limit.gpuTotalMs / baselineMs)}</td>
              ))}
            </tr>
            {baseline.rows.map((row, i) => (
              <tr key={row.queryId}>
                <th scope="row">{row.queryId}</th>
                {limits.map((limit) => {
                  const {gpuMs} = limit.rows[i];
                  if (gpuMs == null) {
                    return <td key={limit.limitBytes} className={ui.failure}>Over limit</td>;
                  }
                  const relative = gpuMs / row.gpuMs!;
                  const color = relative < 1 ? 'var(--faster)' : 'var(--slower)';
                  const intensity = Math.min(1, Math.abs(relative - 1) * 2);
                  return (
                    <td key={limit.limitBytes} title={`${ratio(relative)} vs. ${limitLabel(baseline)}`}
                      style={{backgroundColor: `color-mix(in srgb, ${color} ${intensity * 100}%, transparent)`}}>
                      {formatMs(gpuMs)}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className={styles.chartCaption}>
        Median GPU time includes planning. “Over limit” indicates <code>query_memory_limit_exceeded</code>.
        Totals are available only for complete runs.
      </p>
    </>
  );
}

const columns = [
  ['queryId', 'Query'],
  ['cpuMs', 'CPU'],
  ['gpuMs', 'GPU'],
  ['speedup', 'Speedup'],
  ['cpuPlanningMs', 'CPU planning'],
  ['gpuPlanningMs', 'GPU planning'],
  ['peakGpuMemoryBytes', 'GPU peak'],
  ['rowGroupsSelected', 'Row groups'],
] as const;

type SortKey = (typeof columns)[number][0];

type Sort = {key: SortKey; ascending: boolean};

function Results({rows, sorting: [sort, setSort]}: {
  rows: readonly Row[];
  sorting: ViewState<Sort>;
}): React.ReactElement {
  const sorted = [...rows].sort((a, b) => {
    const delta = sort.key === 'queryId' ? a.queryId.localeCompare(b.queryId) : (a[sort.key] ?? Number.MAX_VALUE) - (b[sort.key] ?? Number.MAX_VALUE);
    return sort.ascending ? delta : -delta;
  });
  const maxSpeedup = Math.max(...rows.filter(isCompared).map((row) => row.speedup));
  return (
    <>
      <p className={styles.chartCaption}>
        CPU and GPU times include planning. Each planning column shows time and its share of that query’s total
        on the same path. Select a heading to sort.
      </p>
      <div className={clsx(ui.tablePanel, 'thin-scrollbar')} role="region" aria-label="Per-query results" tabIndex={0}>
        <table className={clsx(styles.resultsTable, ui.table)}>
          <thead>
            <tr>
              {columns.map(([key, label]) => {
                const active = sort.key === key;
                return (
                  <th key={key} scope="col" aria-sort={active ? (sort.ascending ? 'ascending' : 'descending') : undefined}>
                    <button type="button" onClick={() => setSort({key, ascending: active ? !sort.ascending : key === 'queryId'})}>
                      {label}<span aria-hidden="true">{active ? (sort.ascending ? '↑' : '↓') : '↕'}</span>
                    </button>
                  </th>
                );
              })}
            </tr>
          </thead>
          <tbody>
            {sorted.map((row) => (
              <tr key={row.queryId}>
                <th scope="row">{row.queryId}</th>
                <td className={clsx(!isCompared(row) && ui.failure)}>{cpuTime(row)}</td>
                <td>{formatMs(row.gpuMs)}</td>
                {isCompared(row) ? (
                  <>
                    <td className={ui.speed} style={{backgroundSize: `${100 * row.speedup / maxSpeedup}% 70%`}}>
                      {ratio(row.speedup)}
                    </td>
                    <td>{formatMs(row.cpuPlanningMs)} <span>({percent(row.cpuPlanningMs / row.cpuMs)})</span></td>
                  </>
                ) : <><td>–</td><td>–</td></>}
                <td>{formatMs(row.gpuPlanningMs)} <span>({percent(row.gpuPlanningMs / row.gpuMs)})</span></td>
                <td>{formatGiB(row.peakGpuMemoryBytes)}</td>
                <td>{formatNumber(row.rowGroupsSelected)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </>
  );
}

function Summary({dataset, config}: {dataset: Dataset; config: Config}): React.ReactElement {
  const {summary, rows, memoryLimits} = dataset;
  const failed = rows.filter((row) => !isCompared(row));
  const ids = (group: readonly Row[]) => group.map((row) => row.queryId).join(', ');
  const slow = failed.filter(timedOut);
  const overLimit = failed.filter((row) => !timedOut(row));
  return (
    <>
      <dl className={ui.summary}>
        <div>
          <dt>CPU total</dt>
          <dd>{formatMs(summary.cpuTotalMs)}<small>{percent(summary.cpuPlanningShare)} planning</small></dd>
        </div>
        <div>
          <dt>GPU total</dt>
          <dd>{formatMs(summary.gpuTotalMs)}<small>{percent(summary.gpuPlanningShare)} planning</small></dd>
        </div>
        <div>
          <dt>Geometric mean</dt>
          <dd>{ratio(geometricMeanSpeedup(rows))}<small>CPU / GPU per query</small></dd>
        </div>
        <div>
          <dt>Total time ratio</dt>
          <dd>{ratio(summary.speedup)}<small>CPU / GPU totals</small></dd>
        </div>
        <div>
          <dt>Peak GPU memory</dt>
          <dd>{formatGiB(summary.maxPeakGpuMemoryBytes)}<small>{limitLabel(memoryLimits[0])} limit</small></dd>
        </div>
      </dl>
      {failed.length > 0 && (
        <p className={styles.chartCaption}>
          Totals, planning shares and ratios cover the {rows.length - failed.length} queries that completed on both paths.
          {overLimit.length > 0 && ` On the CPU path, ${ids(overLimit)} ran out of the ${config.cpuMemoryLimitBytes! / bytesPerGiB} GiB memory limit.`}
          {slow.length > 0 && ` On the CPU path, ${ids(slow)} reached the ${config.queryTimeoutSeconds! / 60} minute limit.`}
        </p>
      )}
    </>
  );
}

export default function RelationalBenchmark({suite, logScale = false, benchmark}: {
  suite: string;
  /** Opens the runtime chart on a log scale, for suites whose longest query hides the others. */
  logScale?: boolean;
  benchmark: Benchmark;
}): React.ReactElement {
  const {config, datasets} = benchmark;
  const compact = useWindowSize() === 'mobile';
  const tabGroup = suite.toLowerCase();
  // Keep the same view when comparing scale factors or revisiting a chart.
  const scale = useState(logScale);
  const order = useState(false);
  const unit = useState(false);
  const sorting = useState<Sort>({key: 'queryId', ascending: true});

  const panel = (dataset: Dataset) => {
    const {rows, memoryLimits} = dataset;
    const smallest = memoryLimits.filter((limit) => limit.completedCount === rows.length).at(-1)!;
    return (
      <div className={clsx(styles.benchmark, ui.benchmark)}>
        <Summary dataset={dataset} config={config} />
        <section
          className={clsx(styles.chartCard, styles.tabChartCard, ui.card)}
          aria-label={`${suite} ${dataset.label} benchmarks`}>
          <Tabs lazy className={clsx(styles.chartTabs, ui.tabs)} groupId={`${tabGroup}-chart-tabs`} queryString={false}>
            <TabItem value="runtime" label={compact ? 'Runtime' : 'Per-query runtime'} default>
              <Runtime dataset={dataset} config={config} scale={scale} />
            </TabItem>
            <TabItem value="speedup" label="Speedup">
              <Speedup dataset={dataset} order={order} />
            </TabItem>
            <TabItem value="memory" label={compact ? 'Memory' : 'Memory pressure'}>
              <MemoryPressure limits={memoryLimits} smallest={smallest} unit={unit} />
            </TabItem>
            <TabItem value="limits" label={compact ? 'Limits' : 'Memory limits'}>
              <MemoryLimitTable limits={memoryLimits} smallest={smallest} />
            </TabItem>
            <TabItem value="results" label={compact ? 'Results' : 'Per-query results'}>
              <Results rows={rows} sorting={sorting} />
            </TabItem>
          </Tabs>
        </section>
      </div>
    );
  };

  if (datasets.length === 1) {
    return panel(datasets[0]);
  }
  return (
    <Tabs lazy groupId={`${tabGroup}-dataset-tabs`} queryString={false}>
      {datasets.map((dataset) => (
        <TabItem key={dataset.id} value={dataset.id} label={dataset.label}>
          {panel(dataset)}
        </TabItem>
      ))}
    </Tabs>
  );
}
