import clsx from 'clsx';
import React from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import Tabs from '@theme/Tabs';
import TabItem from '@theme/TabItem';
import {tpchBenchmark} from '@site/src/data/tpchBenchmark';
import {
  bytesPerGiB,
  formatGiB,
  formatGiBShort,
  formatNumber,
  tooltipContentStyle,
  tooltipCursorStyle,
  tooltipItemStyle,
  tooltipLabelStyle,
} from './benchmarkChartUtils';
import styles from './benchmarks.module.css';

// Palette values match the Tremor chart colors.
const colorCpu = '#0071C5'; // cpu-blue
const colorGpu = '#76B900'; // gpu-green
const colorSpeedup = '#10b981'; // emerald
const colorMemory = '#6366f1'; // indigo
const colorMemoryLimited = '#f59e0b'; // amber

function formatMs(value: number): string {
  if (value >= 1000) {
    return `${(value / 1000).toFixed(1)}s`;
  }
  return `${value.toFixed(0)}ms`;
}

function formatSeconds(value: number): string {
  return `${(value / 1000).toFixed(1)}s`;
}

function formatSpeedup(value: number): string {
  return `${value.toFixed(1)}x`;
}

function formatPercent(value: number): string {
  return `${(value * 100).toFixed(value < 0.1 ? 1 : 0)}%`;
}

type TpchConfig = (typeof tpchBenchmark)['config'];
type TpchDataset = (typeof tpchBenchmark)['datasets'][number];
type MemoryLimit = TpchDataset['memoryLimits'][number];

function limitLabel(limit: MemoryLimit): string {
  return `${limit.limitBytes / bytesPerGiB} GiB`;
}

function MemoryLimitTable({limits, queryCount}: {limits: readonly MemoryLimit[]; queryCount: number}): React.ReactElement {
  const baselineMs = limits[0].gpuTotalMs;
  return (
    <div className={clsx(styles.tablePanel, 'thin-scrollbar')}>
      <table className={styles.resultsTable}>
        <thead>
          <tr>
            <th>Limit</th>
            {limits.map((limit) => (
              <th key={limit.limitBytes}>{limitLabel(limit)}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          <tr>
            <td className={styles.queryCell}>Completed</td>
            {limits.map((limit) => (
              <td key={limit.limitBytes}>{limit.completedCount} of {queryCount}</td>
            ))}
          </tr>
          <tr>
            <td className={styles.queryCell}>Total</td>
            {limits.map((limit) => (
              <td key={limit.limitBytes}>{limit.gpuTotalMs == null ? '–' : formatSeconds(limit.gpuTotalMs)}</td>
            ))}
          </tr>
          <tr>
            <td className={styles.queryCell}>Total / {limitLabel(limits[0])} total</td>
            {limits.map((limit) => (
              <td key={limit.limitBytes}>
                {limit.gpuTotalMs == null || baselineMs == null ? '–' : `${(limit.gpuTotalMs / baselineMs).toFixed(2)}x`}
              </td>
            ))}
          </tr>
          {limits[0].rows.map((row, index) => (
            <tr key={row.queryId}>
              <td className={styles.queryCell}>{row.queryId}</td>
              {limits.map((limit) => {
                const {gpuMs} = limit.rows[index];
                return <td key={limit.limitBytes}>{gpuMs == null ? 'over limit' : formatMs(gpuMs)}</td>;
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function TpchDatasetCharts({dataset, config}: {dataset: TpchDataset; config: TpchConfig}): React.ReactElement {
  const {rows, summary, pageCache, memoryLimits} = dataset;
  const mainLimit = memoryLimits[0];
  const smallestComplete = memoryLimits.filter((limit) => limit.completedCount === summary.queryCount).at(-1)!;
  const measurement =
    `Median of ${config.iterations} measured iterations after ${config.warmups} warm-up; each time covers SQL planning and execution. ` +
    `Parquet files ${formatPercent(pageCache.residentFractionBefore)} resident in the OS page cache before the first query ` +
    `and ${formatPercent(pageCache.residentFractionAfter)} after the last; no GPU resident cache.`;
  const runtimeData = rows.map((row) => ({
    query: row.queryId,
    CPU: row.cpuMs,
    GPU: row.gpuMs,
  }));
  const speedupData = rows.map((row) => ({
    query: row.queryId,
    'CPU/GPU': row.speedup,
  }));
  const memorySeries = [
    {name: `${limitLabel(mainLimit)} limit`, limit: mainLimit, color: colorMemory},
    ...(smallestComplete === mainLimit
      ? []
      : [{name: `${limitLabel(smallestComplete)} limit`, limit: smallestComplete, color: colorMemoryLimited}]),
  ];
  const memoryData = rows.map((row, index) => ({
    query: row.queryId,
    ...Object.fromEntries(
      memorySeries.map(({name, limit}) => [name, (limit.rows[index].peakGpuMemoryBytes ?? 0) / bytesPerGiB]),
    ),
  }));

  return (
    <div className={styles.benchmark}>
      <section className={styles.header}>
        <div>
          <ul className={styles.benchmarkFacts}>
            <li>
              <strong>Result:</strong> CPU {formatSeconds(summary.cpuTotalMs)},
              GPU {formatSeconds(summary.gpuTotalMs)}, CPU / GPU{' '}
              {formatSpeedup(summary.speedup)}, planning {formatPercent(summary.cpuPlanningShare)} of CPU time
              and {formatPercent(summary.gpuPlanningShare)} of GPU time, largest GPU memory peak{' '}
              {formatGiB(summary.maxPeakGpuMemoryBytes)}.
            </li>
          </ul>
        </div>
      </section>

      <section className={styles.chartPanel} aria-label="Benchmark charts">
        <div className={`${styles.chartCard} ${styles.tabChartCard}`}>
          <Tabs className={styles.chartTabs} groupId="tpch-chart-tabs" queryString={false}>
            <TabItem value="runtime" label="Per-query runtime" default>
              <p className={styles.chartCaption}>{measurement}</p>
              <div className={styles.chart}>
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={runtimeData} margin={{top: 8, right: 16, left: 0, bottom: 0}}>
                    <CartesianGrid strokeDasharray="3 3" stroke="var(--ifm-color-emphasis-200)" />
                    <XAxis dataKey="query" tick={{fontSize: 12}} />
                    <YAxis tick={{fontSize: 12}} width={58} tickFormatter={formatMs} />
                    <Tooltip
                      contentStyle={tooltipContentStyle}
                      labelStyle={tooltipLabelStyle}
                      itemStyle={tooltipItemStyle}
                      cursor={tooltipCursorStyle}
                      formatter={(value) => formatMs(Number(value))}
                    />
                    <Legend />
                    <Bar dataKey="CPU" fill={colorCpu} />
                    <Bar dataKey="GPU" fill={colorGpu} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </TabItem>
            <TabItem value="speedup" label="Speedup">
              <p className={styles.chartCaption}>CPU time divided by GPU time, both including planning.</p>
              <div className={styles.chart}>
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={speedupData} margin={{top: 8, right: 16, left: 0, bottom: 0}}>
                    <CartesianGrid strokeDasharray="3 3" stroke="var(--ifm-color-emphasis-200)" />
                    <XAxis dataKey="query" tick={{fontSize: 12}} />
                    <YAxis tick={{fontSize: 12}} width={44} tickFormatter={formatSpeedup} />
                    <Tooltip
                      contentStyle={tooltipContentStyle}
                      labelStyle={tooltipLabelStyle}
                      itemStyle={tooltipItemStyle}
                      cursor={tooltipCursorStyle}
                      formatter={(value) => formatSpeedup(Number(value))}
                    />
                    <Bar dataKey="CPU/GPU" fill={colorSpeedup} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </TabItem>
            <TabItem value="memory" label="Memory pressure">
              <p className={styles.chartCaption}>
                Peak GPU memory allocated by each query under the {limitLabel(mainLimit)} limit
                {smallestComplete === mainLimit
                  ? '.'
                  : `, and under ${limitLabel(smallestComplete)}, the smallest measured limit that all ${summary.queryCount} queries fit in.`}
              </p>
              <div className={styles.chart}>
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={memoryData} margin={{top: 8, right: 16, left: 0, bottom: 0}}>
                    <CartesianGrid strokeDasharray="3 3" stroke="var(--ifm-color-emphasis-200)" />
                    <XAxis dataKey="query" tick={{fontSize: 12}} />
                    <YAxis tick={{fontSize: 12}} width={58} tickFormatter={formatGiBShort} />
                    <Tooltip
                      contentStyle={tooltipContentStyle}
                      labelStyle={tooltipLabelStyle}
                      itemStyle={tooltipItemStyle}
                      cursor={tooltipCursorStyle}
                      formatter={(value) => formatGiBShort(Number(value))}
                    />
                    <Legend itemSorter={null} />
                    {memorySeries.map(({name, color}) => (
                      <Bar key={name} dataKey={name} fill={color} />
                    ))}
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </TabItem>
            <TabItem value="limits" label="Memory limits">
              <p className={styles.chartCaption}>
                Median GPU time under each per-attempt memory limit, planning included. “Over limit” queries failed with{' '}
                <code>query_memory_limit_exceeded</code>.
              </p>
              <MemoryLimitTable limits={memoryLimits} queryCount={summary.queryCount} />
            </TabItem>
            <TabItem value="results" label="Per-query results">
              <p className={styles.chartCaption}>
                {summary.queryCount} TPC-H queries. Times include planning; the planning columns show the share.
              </p>
              <div className={clsx(styles.tablePanel, 'thin-scrollbar')}>
                <table className={styles.resultsTable}>
                  <thead>
                    <tr>
                      <th>Query</th>
                      <th>CPU</th>
                      <th>GPU</th>
                      <th>Speedup</th>
                      <th>CPU planning</th>
                      <th>GPU planning</th>
                      <th>GPU memory peak</th>
                      <th>Row groups</th>
                    </tr>
                  </thead>
                  <tbody>
                    {rows.map((row) => (
                      <tr key={row.queryId}>
                        <td className={styles.queryCell}>{row.queryId}</td>
                        <td>{formatMs(row.cpuMs)}</td>
                        <td>{formatMs(row.gpuMs)}</td>
                        <td>{formatSpeedup(row.speedup)}</td>
                        <td>{formatMs(row.cpuPlanningMs)}</td>
                        <td>{formatMs(row.gpuPlanningMs)}</td>
                        <td>{formatGiB(row.peakGpuMemoryBytes)}</td>
                        <td>{formatNumber(row.rowGroupsSelected)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </TabItem>
          </Tabs>
        </div>
      </section>
    </div>
  );
}

export default function TpchBenchmark(): React.ReactElement {
  const {config, datasets} = tpchBenchmark;
  return (
    <Tabs lazy groupId="tpch-dataset-tabs" queryString={false}>
      {datasets.map((dataset) => (
        <TabItem key={dataset.id} value={dataset.id} label={dataset.label}>
          <TpchDatasetCharts dataset={dataset} config={config} />
        </TabItem>
      ))}
    </Tabs>
  );
}
