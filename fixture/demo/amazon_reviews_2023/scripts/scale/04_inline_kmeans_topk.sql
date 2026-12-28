WITH mentions AS (
  SELECT product_id AS id,
    CAST(AVG(CAST(r.text ~* 'battery' AS INT)) AS REAL) AS battery,
    CAST(AVG(CAST(r.text ~* 'connect|bluetooth' AS INT)) AS REAL) AS connection,
    CAST(AVG(CAST(r.text ~* 'sound|volume' AS INT)) AS REAL) AS sound,
    CAST(AVG(CAST(r.text ~* 'comfort|fit' AS INT)) AS REAL) AS comfort,
    CAST(AVG(CAST(r.text ~* 'broke|stopped working' AS INT)) AS REAL) AS durability,
    CAST(AVG(CAST(r.text ~* 'charg' AS INT)) AS REAL) AS charging,
    CAST(AVG(CAST(r.text ~* 'microphone|mic ' AS INT)) AS REAL) AS microphone,
    CAST(AVG(CAST(r.text ~* 'return|refund' AS INT)) AS REAL) AS returns
  FROM reviews r JOIN products p USING (product_id)
  WHERE p.category_l2 = 'Headphones, Earbuds & Accessories'
    AND r.review_time >= '2022-01-01' AND r.review_time < '2023-01-01'
    AND r.rating <= 2 AND r.text IS NOT NULL
  GROUP BY product_id
  HAVING COUNT(*) >= 10
), profiles AS (
  SELECT cluster_id AS id,
    CAST(AVG(battery) AS REAL) AS battery,
    CAST(AVG(connection) AS REAL) AS connection,
    CAST(AVG(sound) AS REAL) AS sound,
    CAST(AVG(comfort) AS REAL) AS comfort,
    CAST(AVG(durability) AS REAL) AS durability,
    CAST(AVG(charging) AS REAL) AS charging,
    CAST(AVG(microphone) AS REAL) AS microphone,
    CAST(AVG(returns) AS REAL) AS returns
  FROM cuvs_kmeans(
    input => (SELECT * FROM mentions ORDER BY id),
    n_clusters => 6, metric => 'sqeuclidean', n_init => 5) k
  JOIN mentions USING (id)
  GROUP BY cluster_id
)
SELECT id AS cluster_id, rank, issue, value AS mean_product_mention_rate
FROM cuvs_top_k(input => (SELECT * FROM profiles), k => 3, select => 'max') t
JOIN (VALUES
  (0, 'battery'), (1, 'connection'), (2, 'sound'), (3, 'comfort'),
  (4, 'durability'), (5, 'charging'), (6, 'microphone'), (7, 'returns')
) AS issues(position, issue) USING (position)
ORDER BY cluster_id, rank;
