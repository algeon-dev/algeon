WITH events AS (
  SELECT user_id, event_type, price,
         event_time < '2023-09-01' AS history,
         event_time >= '2023-08-02' AND event_time < '2023-09-01' AS last_30d
  FROM merrec_events JOIN merrec_items USING (item_id)
  WHERE event_time >= '2023-06-01' AND event_time < '2023-10-01'
), shoppers AS (
  SELECT user_id AS id,
    LN(1 + CAST(COUNT(*) FILTER (WHERE history AND event_type = 'item_view') AS REAL)) AS views,
    LN(1 + CAST(COUNT(*) FILTER (WHERE history AND event_type = 'item_like') AS REAL)) AS likes,
    LN(1 + CAST(COUNT(*) FILTER (WHERE history AND event_type IN ('item_add_to_cart_tap', 'offer_make', 'buy_start')) AS REAL)) AS intents,
    LN(1 + CAST(COUNT(*) FILTER (WHERE history AND event_type = 'buy_comp') AS REAL)) AS buys,
    LN(1 + CAST(COALESCE(SUM(price) FILTER (WHERE history AND event_type = 'buy_comp'), 0) AS REAL)) AS gmv,
    LN(1 + CAST(COUNT(*) FILTER (WHERE last_30d AND event_type = 'item_view') AS REAL)) AS views_30d,
    LN(1 + CAST(COUNT(*) FILTER (WHERE last_30d AND event_type = 'item_like') AS REAL)) AS likes_30d,
    LN(1 + CAST(COUNT(*) FILTER (WHERE last_30d AND event_type IN ('item_add_to_cart_tap', 'offer_make', 'buy_start')) AS REAL)) AS intents_30d,
    LN(1 + CAST(COUNT(*) FILTER (WHERE last_30d AND event_type = 'buy_comp') AS REAL)) AS buys_30d,
    LN(1 + CAST(AVG(price) FILTER (WHERE history) AS REAL)) AS mean_price,
    COUNT(*) FILTER (WHERE last_30d AND event_type = 'buy_comp') > 0 AS recent_buyer,
    COALESCE(BOOL_OR(event_type = 'buy_comp') FILTER (WHERE NOT history), false) AS later_buyer
  FROM events
  GROUP BY user_id
  HAVING COUNT(*) FILTER (WHERE history AND event_type = 'item_view') >= 20
), ranked AS (
  SELECT recent_buyer, later_buyer,
         ROW_NUMBER() OVER (ORDER BY prediction DESC, id) AS rk,
         COUNT(*) OVER () AS shoppers,
         SUM(CAST(recent_buyer AS INT)) OVER () AS rule_size
  FROM cuml_forest_predict(
    input => (SELECT * FROM shoppers),
    input_columns => ['recent_buyer', 'later_buyer'],
    model => 'propensity_xgb.json', model_format => 'xgboost_json')
)
SELECT MAX(shoppers) AS shoppers, MAX(shoppers) / 100 AS top_1pct,
       MAX(rule_size) AS rule_size,
       COUNT(*) FILTER (WHERE later_buyer) AS buyers,
       COUNT(*) FILTER (WHERE later_buyer AND rk <= shoppers / 100) AS model_top_1pct_buyers,
       COUNT(*) FILTER (WHERE later_buyer AND rk <= rule_size) AS model_rule_size_buyers,
       COUNT(*) FILTER (WHERE later_buyer AND recent_buyer) AS rule_buyers
FROM ranked;
