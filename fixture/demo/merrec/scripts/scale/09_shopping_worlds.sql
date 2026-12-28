WITH fans AS (
  SELECT DISTINCT -(user_id + 1) AS src, CAST(brand_id AS BIGINT) AS dst
  FROM merrec_events JOIN merrec_items USING (item_id)
  WHERE event_type = 'item_like' AND brand_id <> 0
), top_brands AS (
  SELECT dst AS brand_id, COUNT(*) AS fans FROM fans GROUP BY dst ORDER BY fans DESC, dst LIMIT 5000
), names AS (
  SELECT CAST(brand_id AS BIGINT) AS brand_id, MIN(brand_name) AS brand_name
  FROM merrec_items GROUP BY brand_id
)
SELECT w.community AS world,
       COUNT(*) OVER (PARTITION BY w.community) AS brands,
       SUM(t.fans) OVER (PARTITION BY w.community) AS fan_links,
       ROW_NUMBER() OVER (PARTITION BY w.community ORDER BY t.fans DESC, n.brand_name) AS rk,
       n.brand_name, t.fans
FROM cugraph_leiden(
  edges => (
    SELECT first AS src, second AS dst, similarity AS weight
    FROM cugraph_jaccard(
      edges => (SELECT src, dst FROM fans),
      vertex_pairs => (SELECT a.brand_id AS first, b.brand_id AS second
                       FROM top_brands a JOIN top_brands b ON a.brand_id < b.brand_id),
      directed => false)
    WHERE similarity >= 0.02),
  directed => false, resolution => 3, seed => 42) w
JOIN top_brands t ON t.brand_id = w.vertex
JOIN names n ON n.brand_id = w.vertex
QUALIFY rk <= 5 AND brands >= 15
ORDER BY fan_links DESC, rk;
