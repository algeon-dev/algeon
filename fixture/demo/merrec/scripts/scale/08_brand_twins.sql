WITH fans AS (
  SELECT DISTINCT -(user_id + 1) AS src, CAST(brand_id AS BIGINT) AS dst
  FROM merrec_events JOIN merrec_items USING (item_id)
  WHERE event_type = 'item_like' AND brand_id <> 0
), brands AS (
  SELECT dst AS id, COUNT(*) AS fans FROM fans GROUP BY dst ORDER BY fans DESC, dst LIMIT 2000
), names AS (
  SELECT CAST(brand_id AS BIGINT) AS id, MIN(brand_name) AS name
  FROM merrec_items GROUP BY brand_id
), top_brands AS (
  SELECT id, name, fans FROM brands JOIN names USING (id)
)
SELECT a.name AS brand_a, b.name AS brand_b,
       a.fans AS fans_a, b.fans AS fans_b, r.similarity AS jaccard
FROM cugraph_jaccard(
  edges => (SELECT src, dst FROM fans),
  vertex_pairs => (SELECT a.id AS first, b.id AS second
                   FROM brands a JOIN brands b ON a.id < b.id),
  directed => false) r
JOIN top_brands a ON a.id = r.first
JOIN top_brands b ON b.id = r.second
ORDER BY r.similarity DESC, brand_a
LIMIT 30;
