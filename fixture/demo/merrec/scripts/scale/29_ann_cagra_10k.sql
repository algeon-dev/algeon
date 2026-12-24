SELECT COUNT(*) AS neighbor_rows, COUNT(DISTINCT query_id) AS shoppers, AVG(distance) AS mean_distance
FROM cuvs_cagra(
  dataset => (SELECT * FROM mr_taste64 ORDER BY id),
  queries => (SELECT * FROM mr_taste64 ORDER BY id LIMIT 10000),
  k => 10, metric => 'sqeuclidean', graph_degree => 32, intermediate_graph_degree => 64, build_algo => 'nn_descent'
);
