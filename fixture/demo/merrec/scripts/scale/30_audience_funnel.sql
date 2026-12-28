WITH pokemon AS (
  SELECT user_id,
         BOOL_OR(event_type = 'buy_comp' AND event_time >= '2023-07-01'
                 AND event_time < '2023-09-01') AS seed,
         BOOL_OR(event_type = 'item_view' AND event_time < '2023-09-01') AS viewer,
         BOOL_OR(event_type = 'buy_comp' AND event_time >= '2023-09-01') AS later_buyer
  FROM merrec_events JOIN merrec_items USING (item_id)
  WHERE brand_id = 17470
  GROUP BY user_id
), seeds AS (
  SELECT * FROM mr_taste64 WHERE id IN (SELECT user_id FROM pokemon WHERE seed)
), candidates AS (
  SELECT * FROM mr_taste64 WHERE id NOT IN (SELECT user_id FROM pokemon WHERE seed)
), graph_audience AS (
  SELECT c.id
  FROM cugraph_personalized_pagerank(
    edges => (SELECT -(user_id + 1) AS src, CAST(brand_id AS BIGINT) AS dst
              FROM merrec_events JOIN merrec_items USING (item_id)
              WHERE event_type = 'item_like' AND brand_id <> 0 AND event_time < '2023-09-01'),
    personalization => (SELECT 17470 AS vertex, 1.0 AS value),
    directed => false) p
  JOIN candidates c ON p.vertex = -(c.id + 1)
  ORDER BY p.value DESC, c.id
  LIMIT 20000
), taste_audience AS (
  SELECT DISTINCT neighbor_id AS id
  FROM cuvs_brute_force_knn(
    dataset => (SELECT * FROM candidates ORDER BY id),
    queries => (SELECT * FROM seeds ORDER BY id),
    k => 20, metric => 'sqeuclidean')
), features AS (
  SELECT user_id AS id,
    LN(1 + CAST(COUNT(*) FILTER (WHERE event_type = 'item_view') AS REAL)) AS views,
    LN(1 + CAST(COUNT(*) FILTER (WHERE event_type = 'item_like') AS REAL)) AS likes,
    LN(1 + CAST(COUNT(*) FILTER (WHERE event_type IN ('item_add_to_cart_tap', 'offer_make', 'buy_start')) AS REAL)) AS intents,
    LN(1 + CAST(COUNT(*) FILTER (WHERE event_type = 'buy_comp') AS REAL)) AS buys,
    LN(1 + CAST(COALESCE(SUM(price) FILTER (WHERE event_type = 'buy_comp'), 0) AS REAL)) AS gmv,
    LN(1 + CAST(COUNT(*) FILTER (WHERE event_type = 'item_view' AND event_time >= '2023-08-02') AS REAL)) AS views_30d,
    LN(1 + CAST(COUNT(*) FILTER (WHERE event_type = 'item_like' AND event_time >= '2023-08-02') AS REAL)) AS likes_30d,
    LN(1 + CAST(COUNT(*) FILTER (WHERE event_type IN ('item_add_to_cart_tap', 'offer_make', 'buy_start') AND event_time >= '2023-08-02') AS REAL)) AS intents_30d,
    LN(1 + CAST(COUNT(*) FILTER (WHERE event_type = 'buy_comp' AND event_time >= '2023-08-02') AS REAL)) AS buys_30d,
    LN(1 + CAST(AVG(price) AS REAL)) AS mean_price
  FROM merrec_events JOIN merrec_items USING (item_id)
  WHERE event_time >= '2023-06-01' AND event_time < '2023-09-01'
  GROUP BY user_id
), shoppers AS (
  SELECT c.id,
         COALESCE(p.viewer, false) AS viewer,
         COALESCE(p.later_buyer, false) AS later_buyer,
         g.id IS NOT NULL AS in_graph,
         t.id IS NOT NULL AS in_taste,
         g.id IS NOT NULL OR t.id IS NOT NULL AS in_pool,
         COALESCE(s.prediction, 0) AS score
  FROM candidates c
  LEFT JOIN pokemon p ON p.user_id = c.id
  LEFT JOIN graph_audience g ON g.id = c.id
  LEFT JOIN taste_audience t ON t.id = c.id
  LEFT JOIN cuml_forest_predict(
    input => (SELECT * FROM features),
    model => 'propensity_xgb.json', model_format => 'xgboost_json') s ON s.id = c.id
), ranked AS (
  SELECT *,
         ROW_NUMBER() OVER (ORDER BY score DESC, id) AS rank_all,
         ROW_NUMBER() OVER (PARTITION BY viewer ORDER BY score DESC, id) AS rank_viewers,
         ROW_NUMBER() OVER (PARTITION BY in_pool ORDER BY score DESC, id) AS rank_pool
  FROM shoppers
)
SELECT stage, audience, COUNT(*) AS shoppers,
       COUNT(*) FILTER (WHERE later_buyer) AS pokemon_buyers_sep_oct,
       AVG(CAST(later_buyer AS DOUBLE)) AS purchase_rate
FROM ranked CROSS JOIN (VALUES
  (1, 'all eligible shoppers'),
  (2, 'viewed a Pokemon listing before September'),
  (3, 'graph affinity: top 20,000 by personalized PageRank'),
  (4, 'taste lookalikes: 20 nearest neighbors of each seed buyer'),
  (5, 'graph affinity or taste lookalike'),
  (6, 'model-ranked top 5,000 of all eligible shoppers'),
  (7, 'model-ranked top 5,000 of previous viewers'),
  (8, 'model-ranked top 5,000 of graph or taste')
) AS stages(stage, audience)
WHERE stage = 1
   OR (stage = 2 AND viewer)
   OR (stage = 3 AND in_graph)
   OR (stage = 4 AND in_taste)
   OR (stage = 5 AND in_pool)
   OR (stage = 6 AND rank_all <= 5000)
   OR (stage = 7 AND viewer AND rank_viewers <= 5000)
   OR (stage = 8 AND in_pool AND rank_pool <= 5000)
GROUP BY stage, audience
ORDER BY stage;
