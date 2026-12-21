---
title: "Introducing Algeon: Graph analysis, vector search and machine learning in SQL"
sidebar_label: "Introducing Algeon"
description: "An agent ranks brands by changes in affinity with Barbie fans across 1.27 billion marketplace events. We check the ranking against product titles and other brands."
slug: introducing-algeon
date: 2026-10-15
tags: [announcement]
authors: morris
---

import CodeBlock from '@theme/CodeBlock';
import Link from '@docusaurus/Link';
import Table from '@site/src/theme/MDXComponents/Table';
import {AgentLoopFigure, BarbieTitleShareFigure, GlueVsPlanFigure, QueryInterfaceFigure} from '@site/src/components/blog/IntroFigures';
import session from '@site/static/data/merrec-agent-session.json';
import barbie from '@site/static/data/merrec-scale-barbie-tie-ins.json';
import listingCheck from '@site/static/data/merrec-barbie-listing-check.json';
import funnel from '@site/static/data/merrec-scale-audience-funnel.json';
import controls from '@site/static/data/merrec-barbie-control-seeds.json';

export const stepOf = id => session.steps.find(item => item.step === id);
export const seconds = value => value.toFixed(2);
export const wholeMs = value => Math.round(value * 1000).toLocaleString('en-US');
export const gib = bytes => (bytes / 2 ** 30).toFixed(2);
export const peakOf = capture => gib(Math.max(...capture.runs.map(run => run.allocator_peak_bytes)));
export const byStage = Object.fromEntries(funnel.records.map(row => [row.stage, row]));
export const nyx = listingCheck.records.find(row => row.brand_name === 'NYX');
export const swift = listingCheck.records.find(row => row.brand_name === 'Taylor Swift');
export const nyxListing = listingCheck.listing_records.find(row => row.brand_name === 'NYX');

Which brands gained the most affinity with Barbie fans around the film's
July 2023 release? An agent queried [MerRec](/guides/datasets/merrec), a dataset
of 1.27 billion marketplace events, over Arrow Flight SQL. The cosmetics brand
NYX ranked first and Taylor Swift fifth. Did Barbie merchandise explain either result?
{/* truncate */}

Algeon runs graph algorithms, vector search and machine learning as SQL table
functions. For the ranking, SQL selected likes, graph algorithms measured
brand affinity and a join attached brand names. To check the merchandise
explanation, we could query product titles through the same interface.

## Replacing glue code with in-plan UDTFs

With separate SQL and graph tools, an application often exports rows, builds
a graph, runs an algorithm and imports the scores for another join. In Algeon,
you pass a subquery and algorithm parameters to a user-defined table function
(UDTF). The engine runs the operations and manages their memory.

<GlueVsPlanFigure
  caption="Joins and aggregations can use the rows returned by a table function in the same query."
/>

We built two graphs connecting shoppers to the brands they liked, one for
May and June and one for July and August. Personalized PageRank starts from the Barbie vertex and
scores connections through that graph. Dividing each score by ordinary
PageRank adjusts for the brand's overall graph score. We call this ratio
its affinity to Barbie's audience.

The query compares affinity across the periods, keeps brands with at least
1,000 distinct fans in both, and ranks the relative change. The July-August
window starts on July 1, twenty days before the film opened, so the comparison
includes the weeks leading up to the release. The SQL preview ends after
the four graph calls.

<CodeBlock language="sql" previewBefore="), fans AS (">{barbie.sql}</CodeBlock>

<Table>
<thead><tr><th>Brand</th><th>May-June affinity</th><th>July-August affinity</th><th>Change</th></tr></thead>
<tbody>{barbie.records.filter((row, index) => index < 4 || row.brand_name === 'Taylor Swift').map(row => <tr key={row.brand_name}><td>{row.brand_name}</td><td>{row.lift_before.toFixed(2)}</td><td>{row.lift_after.toFixed(2)}</td><td>{row.lift_change.toFixed(2)}×</td></tr>)}</tbody>
</Table>

The graph inputs are [subqueries in the plan](/design/gpu-table-functions#an-algorithm-inside-a-query).
Changing a date filter or seed requires editing the SQL. The like graphs and
intermediate results remain in GPU memory during this query; graph
construction is included in the measured time.

The ranking returned {stepOf(5).rows.length} brands in
{seconds(stepOf(5).elapsed_s)} seconds in the session replay. In separate
repeated runs, its median was {seconds(barbie.median_elapsed_s_after_first)}
seconds after the first run. An equivalent CPU workflow using 32-thread
DuckDB and igraph took a median of 23.3 seconds on the same host and returned
identical top-25 rankings. The [case study](/guides/datasets/merrec#barbie)
includes the timing breakdown.

<div className="fineprint">

GPU timings in this post use an NVIDIA RTX PRO 6000 with a 90 GiB query
grant and `native_required` mode. Source Parquet files were staged on local
NVMe and held in the OS page cache for both the GPU and CPU comparisons.

</div>

## Testing follow-up hypotheses on the working set

A change in graph affinity leaves its cause open. Barbie merchandise could
account for some of the ranking. Broader summer trends or an overlapping
collector audience could also contribute. We followed the ranking with a
product-title check and two reruns using other seed brands. These were
separate queries after the recorded agent session.

The title check counts likes on listings whose names contain "Barbie" over
the two periods. For NYX, that share rose from
{nyx.barbie_pct_may_june.toFixed(2)}% to
{nyx.barbie_pct_july_august.toFixed(2)}%, with listings such as
"{nyxListing.name}". For Taylor Swift, only {swift.barbie_likes_july_august}
of {swift.total_likes_july_august.toLocaleString('en-US')} July-August likes
went to matching listings.

<BarbieTitleShareFigure
  records={listingCheck.records}
  caption={<>Share of likes on listings with "Barbie" in the title, before
  and during the release period. NYX, Primark, ALDO, and AMC show substantial
  increases; Taylor Swift's share remains below 0.1%.</>}
/>

These results support a merchandise explanation for NYX, Primark, ALDO, and
AMC. The name match is an imperfect measure: seller descriptions and color
names can also contain "Barbie". It does not establish what caused the graph
affinity to change.

Next, we reran the graph query with Nike and Hot Wheels as seeds, changing
the seed brand id and its exclusion from the results. None of those four
brands appeared among Nike's 25 largest affinity changes. With Hot Wheels,
NYX, ALDO, and Primark appeared with smaller changes; AMC was absent from
the top 25. The Hot Wheels result is consistent with an overlapping Mattel
collector audience. These comparisons help distinguish the rankings, though
absence from a top-25 list cannot rule out a broader seasonal change.

The Hot Wheels and Nike reruns took
{seconds(controls.hot_wheels.median_elapsed_s_after_first)} and
{seconds(controls.nike.median_elapsed_s_after_first)} seconds respectively,
using medians after the first run. The [full investigation](/guides/datasets/merrec#barbie)
contains the follow-up SQL and all result rows. Taylor Swift's rise remains
unexplained.

## Chaining multiple algorithms in one query

To select 5,000 shoppers for
a Pokemon promotion, the [campaign query](/guides/datasets/merrec#audience-funnel)
combines graph affinity, vector similarity, and model scores.

Personalized PageRank from the Pokemon brand identifies graph candidates.
Exact nearest-neighbor search finds eligible shoppers with tastes similar
to historical buyers. An offline-trained XGBoost model ranks the union of
these candidates, and the query keeps the top 5,000. A final aggregation
counts how many bought Pokemon products in the following two months.

<QueryInterfaceFigure
  caption={<>Eligibility filters, graph candidates, vector neighbors, and
  model scores form one SQL query. Candidate limits and algorithm parameters
  can be changed in that query.</>}
/>

The query compares that shortlist with two others: the top 5,000 among all
eligible shoppers and the top 5,000 who previously viewed a Pokemon listing.

<Table>
<thead><tr><th>Candidate pool</th><th>Shortlist size</th><th>Bought Pokemon in Sep-Oct</th></tr></thead>
<tbody>{[
  {stage: 6, label: 'All eligible shoppers'},
  {stage: 7, label: 'Previous Pokemon viewers'},
  {stage: 8, label: 'Graph or taste candidates'},
].map(({stage, label}) => <tr key={stage}><td>{label}</td><td>{byStage[stage].shoppers.toLocaleString('en-US')}</td><td>{byStage[stage].pokemon_buyers_sep_oct}</td></tr>)}</tbody>
</Table>

The combined graph and vector shortlist included
{byStage[8].pokemon_buyers_sep_oct - byStage[7].pokemon_buyers_sep_oct} more
shoppers who later bought Pokemon items than the shortlist based on prior views.
The combined list didn't require a previous view. This is a historical
comparison; an online randomized trial would be needed to measure whether
sending the promotion caused additional purchases.

The query ran in a median of {seconds(funnel.median_elapsed_s_after_first)}
seconds after the first run. Intermediate results stayed in GPU memory
across cuGraph, cuVS, and cuML, including the candidate relations used by
the model and the scores consumed by the final SQL.

## A working set for each question

Both examples select algorithm inputs from a larger dataset. The Barbie
query builds graphs from distinct shopper-brand likes in each period. The
campaign query restricts vector search to eligible shoppers. SQL expresses
those filters and joins before the algorithm runs, forming the working set
for that question.

Memory requirements include graph construction, algorithm scratch space,
and intermediate results as well as the input rows. Across the recorded
runs, peak query allocations were {peakOf(barbie)} GiB for Barbie and
{peakOf(funnel)} GiB for the campaign, within the configured 90 GiB grant.

Algeon currently runs each query on one GPU and does not spill to disk.
A query whose allocations exceed its grant fails. Filters and candidate
limits therefore affect both the analytical question and whether it fits
the available memory.

## Built for the agent's loop

The opening session shows how an agent can discover and use this SQL
interface. It made five Flight SQL calls: two catalog reads for graph
functions and their signatures, a brand-id lookup, an `EXPLAIN GPU` check
for native coverage, and the ranking query.

<Table>
<thead><tr><th>Step</th><th>Purpose</th><th style={{textAlign: 'right'}}>Elapsed</th></tr></thead>
<tbody>{session.steps.map(item => <tr key={item.step}><td>{item.step}</td><td>{item.intent}</td><td style={{whiteSpace: 'nowrap', textAlign: 'right'}}>{wholeMs(item.elapsed_s)} ms</td></tr>)}</tbody>
</Table>

The agent wrote the statements in order after reading each response on
October 12. The timings above come from replaying those statements on
October 15 against an updated server. The [session record](/data/merrec-agent-session.json)
documents the replay method and results.

Errors also provide information for revising a query. A separate probe asked
for a `score` column when `cugraph_personalized_pagerank` returns `vertex`
and `value`. Flight returned this error in
{Math.round(session.probes.find(probe => probe.error.includes('No field named score')).elapsed_s * 1000)} milliseconds:

<CodeBlock language="text" className="wrap-lines">{'Flight returned invalid argument error, with message: No field named score. Valid fields are vertex, value.'}</CodeBlock>

The schema check returned valid column names during planning, before GPU
execution or device buffer allocation. The calling application can use
those names to revise the query.

The application remains responsible for choosing questions, generating SQL,
and evaluating the results. Its domain mapping, or ontology, connects terms
such as "brand" and "shopper" to tables, keys, and predicates. When several
engines serve the lake, the application also tracks their available
functions and chooses where to submit each query.

Algeon combines Apache DataFusion with NVIDIA RAPIDS. DataFusion parses SQL
and optimizes the plan. Algeon executes supported relational operators and
[`cuGraph`](/cugraph), [`cuVS`](/cuvs), and [`cuML`](/cuml) table functions on
the GPU. Native stages can keep intermediate relations there until the
final rows return as Arrow record batches. Execution mode controls whether
unsupported operators stay on DataFusion's CPU path or cause planning to
fail; the examples here require native execution. Each GPU query attempt
receives a fixed [memory grant](/design/memory-and-query-lifetime), enforced during execution.

## Beside the engines already on the lake

Algeon targets investigations over prepared data. In an existing deployment,
Spark jobs can continue preparing Parquet tables, while engines such as
Trino, ClickHouse, or StarRocks serve the application's standard analytical
queries. The application can submit graph, vector, and ML queries to Algeon
against those Parquet files.

<AgentLoopFigure
  olap
  caption={<>The application maps domain terms to tables and functions,
  selects an engine, and submits SQL through its backend service. Algeon
  executes the graph, vector, and ML queries; results return to the
  application for evaluation and follow-up questions.</>}
/>

These examples use local Parquet copies on the GPU host. Algeon does not
provide Trino or ClickHouse connectors. The [roadmap](/reference/roadmap)
excludes adapters for engines other than DataFusion.

## Known gaps

The table describes the October 2026 runs. For current support, see
[Iceberg catalogs](/integration/data-sources#iceberg-support), [object storage](/design/data-path#object-storage-and-libcurl)
and [aggregate spill to host memory](/design/memory-and-query-lifetime#host-spill).

<Table>
<thead><tr><th>Gap</th><th>At publication</th><th>Plans at publication</th></tr></thead>
<tbody>
<tr><td>Object storage reads</td><td>No direct RDMA from cloud object storage. KvikIO read local NVMe files in compatibility mode through pinned host buffers.</td><td>GDS and cuObject reads from shared object storage, <Link to="/reference/roadmap#longer-term">longer term</Link></td></tr>
<tr><td>Lakehouse table formats</td><td>Standalone Parquet files only. The engine did not resolve Iceberg metadata, manifests or snapshots.</td><td>Managed Iceberg tables, <Link to="/reference/roadmap#mid-term">mid term</Link></td></tr>
<tr><td>One GPU, no spill</td><td>Independent queries could run on different devices. Each query had to fit its grant, including graph construction and scratch space.</td><td>Disk spilling through cuCascade and multi-GPU execution, <Link to="/reference/roadmap#longer-term">longer term</Link></td></tr>
<tr><td style={{whiteSpace: 'nowrap'}}>Per-query artifacts</td><td>Vector indexes, graph topologies, and fitted models are built per execution, and forest inference reads its model file during planning for each statement. A bounded server can retain constructed graphs across calls for a subset of algorithms.</td><td>Persistent cross-query artifacts in a future release</td></tr>
<tr><td style={{whiteSpace: 'nowrap'}}>GPU relational coverage</td><td>A subset of SQL and of Arrow types. Nested and binary types and most list shapes stay on the CPU path.</td><td>The <Link to="/reference/native-sql-support">native SQL reference</Link> lists supported operators and type mappings</td></tr>
</tbody>
</Table>

## Next

In a [follow-up post](/blog/decision-model-in-the-loop), we use a model to
classify catalog entries, rebuild a brand graph and check how the ranking changes.

To try Algeon on Linux with an NVIDIA GPU, [run the Docker image](/build/docker#run-the-server) or
[build from source](/build/from-source). Follow the
[MerRec setup](https://github.com/algeon-dev/algeon/blob/main/fixture/demo/merrec/scripts/scale/README.md)
to reproduce the queries and measurements. Report issues or request operator
support on [GitHub](https://github.com/algeon-dev/algeon/issues).
