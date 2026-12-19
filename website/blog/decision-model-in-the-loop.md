---
title: "Decision Models in the Query Loop: How catalog labels change a brand ranking"
sidebar_label: "Decision Models in the Query Loop"
description: "Rebuild a graph of 5,000 brands with model classifications, compare the ranking with a manual filter and count distinct fans across duplicate brand IDs."
slug: decision-model-in-the-loop
date: 2026-10-19
tags: [jev, cugraph]
authors: morris
---

import CodeBlock from '@theme/CodeBlock';
import Table from '@site/src/theme/MDXComponents/Table';
import {DecisionLoopFigure, RankShiftFigure} from '@site/src/components/blog/DecisionFigures';
import bridges from '@site/static/data/merrec-decision-bridges.json';
import twins from '@site/static/data/merrec-decision-twins.json';

export const n = value => value.toLocaleString('en-US');
export const usd = value => `$${value.toFixed(4)}`;
export const all = bridges.windows.all;
export const sepOct = bridges.windows.sep_oct;
export const stage = (window, name) => window.stages.find(item => item.name === name);
export const purifiedTop = all.ranking.filter(row => row.purified_rank !== null && row.purified_rank <= 15)
  .sort((a, b) => a.purified_rank - b.purified_rank);
export const byName = name => all.ranking.find(row => row.name === name);
export const claires = all.review_queue.find(row => row.name === "Claire's");
export const dior = twins.clusters.find(row => row.canonical_name === 'Christian Dior');
export const estimate = twins.full_pairwise_cost_estimate;
export const unjudged = all.ranking.filter(row => row.purified_rank !== null && row.purified_rank <= 120 && row.band === null).length;

Which brands connect different groups of shoppers? In the
[MerRec case study](/guides/datasets/merrec#bridges), we ranked 5,000 brands
by betweenness centrality in a graph of shared fans. The top entry was
“As Seen on TV.” Walmart ranked seventh.

We wanted to compare standalone brands. Of the top 20 entries, our policy
rejected 12 and flagged two for review. Filtering the results moved Samsung
from sixth to first. Rebuilding the graph without the excluded entries also
put Samsung first, but nearly doubled its score.
{/* truncate */}

We used a hosted model ([Jev 1.13](https://docs.typesafe.ai/model-jaggedness/jev-1.13))
to classify catalog entries, then applied a fixed policy to its answers.
We compared the resulting ranking with a hand-written exclusion list and
repeated the analysis for a shorter period.

## Deleting from the output is not enough

Betweenness centrality measures how often a node lies on shortest paths
between other nodes. A final `WHERE brand NOT IN (...)` hides Walmart's row,
but the scores still reflect paths through Walmart.

Instead, the query joins the `fans` CTE to `brand_ontology` before selecting
the top 5,000 brands. It keeps entries the policy accepted and those it has
not evaluated yet. It excludes both rejected entries and those awaiting review.

<CodeBlock language="sql" className="no-collapse" folds={[
  {from: '), top_brands AS (', label: 'the rest of the bridges query, unchanged'},
]}>{bridges.sql.recompute}</CodeBlock>

## The loop

<DecisionLoopFigure
  caption="The application registers its decisions as a Parquet table. The next ranking query reads that table."
/>

We start with the top 120 entries from the original ranking. A second query
collects listing counts, distinct categories, the most common category paths,
mean price and four sample titles for each entry. The model sees this catalog
data, but no graph structure or centrality scores.

For each candidate, the model answers three structured questions:

1. Is this a standalone brand, a multi-brand retailer, a store brand or a catch-all label? How confident is that classification?
2. What is the probability that the entry is a standalone brand?
3. On a scale of 0 to 3, how much does the entry mix unrelated communities?

The policy uses the first two answers. It accepts `standalone_brand` entries
with a standalone probability of at least {bridges.policy.accept_min.toFixed(2)}.
It rejects entries below {bridges.policy.review_min.toFixed(2)} and sends the
rest to a human reviewer.

We cache decisions by a hash of the catalog context. When the same context
appears again, we reuse the answer without another model call.

## Two passes rebuild the ranking

After the first rebuild, {all.passes[1].new_entries} new entries appeared in
the top 120. We classified those entries and rebuilt the graph again. That
left {unjudged} entries in the top 120 that the model had never seen.
The two ranking queries over 182.9 million likes took
{stage(all, 'recompute').elapsed_s.toFixed(2)} and
{stage(all, 'recompute_pass2').elapsed_s.toFixed(2)} seconds in this run.
The table reports model costs and wall times separately.

<Table>
<thead><tr><th>Pass</th><th>Entries</th><th>New</th><th>Accept</th><th>Review</th><th>Reject</th><th>Model calls</th><th>Cost</th><th>Wall</th></tr></thead>
<tbody>{all.passes.map((pass, index) => <tr key={pass.pass}><td>{pass.pass}</td><td>{all.decisions[index].entities}</td><td>{pass.new_entries}</td><td>{pass.new_band_counts.accept}</td><td>{pass.new_band_counts.review}</td><td>{pass.new_band_counts.reject}</td><td>{all.decisions[index].api_calls}</td><td>{usd(all.decisions[index].cost_usd)}</td><td>{all.decisions[index].wall_s.toFixed(1)} s</td></tr>)}</tbody>
</Table>

<RankShiftFigure
  rows={purifiedTop.map(row => ({name: row.name, original_rank: row.original_rank, postfilter_rank: row.postfilter_rank, purified_rank: row.purified_rank}))}
  caption="Filtering the original results kept 11 of the rebuilt top 15 in a different order. It missed Bella, which ranked outside the original top 120."
/>

Conair started at rank {byName('Conair').original_rank}. Filtering the results
moved it to {byName('Conair').postfilter_rank}, but rebuilding the graph moved it
to {byName('Conair').purified_rank}. Black & Decker followed a similar pattern:
{byName('Black & Decker').original_rank} originally, {byName('Black & Decker').postfilter_rank}
after filtering and {byName('Black & Decker').purified_rank} after rebuilding.

Claire's was one of {all.review_queue.length} entries sent for review. The model
gave it a standalone probability of {claires.is_standalone_brand.toFixed(2)}
but classified it as `multi_brand_retailer` with confidence
{claires.entity_kind_p.toFixed(2)}. The policy excluded it pending review.

## Validating with a hand list and a second window

**Would a manual filter give the same ranking?** We rebuilt the graph with a
list of {all.denylist_vs_model.denylist_size} retailers and catch-all labels.
The two rankings shared 13 of the top 15 brands. The model policy excluded
{all.denylist_vs_model.only_model.length} entries absent from the list, including
Bioworld and Custom Accessories. It kept {all.denylist_vs_model.only_denylist.length}
entries the list excluded. Disagreement alone doesn't tell us which was right.

**What changed in September and October?** When we restricted the graph to
those months, {sepOct.denylist_vs_model.denylist_unmatched.length} names on the
list were absent from the top 120. The policy excluded
{sepOct.denylist_vs_model.only_model.length} entries outside the list, including
Amazon, Sephora and QVC. We reused {sepOct.totals.registry_hits} of
{sepOct.totals.entities} decisions. The remaining {sepOct.totals.api_calls}
model calls cost {usd(sepOct.totals.cost_usd)}.

## Solving entity fragmentation with the same loop

How many fans does Dior have? The catalog lists both “Dior” and “Christian Dior.”
Counting either ID alone misses fans. Adding the two counts includes some people twice.

Comparing all {n(estimate.pairs)} pairs of 20,000 brand names would cost about
${Math.round(estimate.estimated_cost_usd).toLocaleString('en-US')} at this run's
average price per decision. We did not run that comparison.

Instead, SQL ranked pairs of the top 2,000 brands by the Jaccard similarity of
their fan sets. The model evaluated the 120 pairs with the most overlap using
that score and their catalog data. The calls took {twins.decisions[0].wall_s.toFixed(1)} seconds and cost
{usd(twins.decisions[0].cost_usd)}. The policy accepts {twins.band_counts.accept} pairs,
flags {twins.band_counts.review} for review, and rejects {twins.band_counts.reject}.
Rejected pairs included Hello Kitty and Sanrio, and Konami and Yu-Gi-Oh!

Each accepted pair becomes an edge. `cugraph_weakly_connected_components` groups
the IDs, then SQL counts distinct shoppers who liked any ID in each group.

<Table>
<thead><tr><th>Brand</th><th>Most fans on one id</th><th>Both ids summed</th><th>Distinct fans</th><th>Gain</th></tr></thead>
<tbody>{twins.clusters.slice(0, 6).map(row => <tr key={row.canonical_id}><td>{row.canonical_name}</td><td>{n(row.primary_fans)}</td><td>{n(row.naive_sum_fans)}</td><td>{n(row.exact_union_fans)}</td><td>+{row.gain_pct.toFixed(1)}%</td></tr>)}</tbody>
</Table>

The larger Dior ID had {n(dior.primary_fans)} fans. The two IDs together had
{n(dior.exact_union_fans)} distinct fans, with {n(dior.naive_sum_fans - dior.exact_union_fans)}
people in both sets. See [all {twins.clusters.length} merged groups](/guides/datasets/merrec#brand-twins).

For comparison, a name search using word trigrams at a similarity threshold
of {twins.trigram_control.threshold} found {twins.trigram_control.accepted_found}
of the {twins.trigram_control.accepted_aliases} accepted pairs across 20,000 names.
It missed TXT and Tomorrow X Together, Bape and A Bathing Ape, and the Dior
pair. It also proposed Air Jordan and Jordan, which the policy sent for review.

## Practical lessons for decision loops

- **Limit model calls with SQL.** Rank candidates first. A pair outside the
  shortlist won't be evaluated, even if the two names refer to the same brand.
- **Rebuild the graph before comparing scores.** Run the same query with a
  manual filter and a second date range to see which results depend on the policy.
- **Keep a record of decisions.** Store classifications and probabilities with
  the context hash so you can replay the query and review conflicting answers.

## Reproduce

The [MerRec case study](/guides/datasets/merrec#bridges) includes the SQL,
results and data sources. Download the [bridges](/data/merrec-decision-bridges.json)
and [twins](/data/merrec-decision-twins.json) captures for the questions,
policies, queries and measurements (CC BY-NC).

Run [`fixture/demo/decision_models`](https://github.com/algeon-dev/algeon/tree/main/fixture/demo/decision_models)
in replay mode to use the recorded decisions without external API calls.
Live runs require your own model endpoint.
