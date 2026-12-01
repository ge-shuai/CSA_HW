# CAVIAR dataset: quick structural check

- Nodes: 110; directed arcs: 295; undirected unique edges: 205
- Density (undirected): 0.0342; reciprocal pairs: 90; self-loops: 0
- Weak components: 1; giant component: 110 (100.0%)
- Avg degree: 3.73; avg strength: 64.5; assortativity: -0.362
- Avg clustering: 0.335; transitivity: 0.123; avg path (giant): 2.655; diameter: 5
- Edge weight: min=1, max=337, mean=12.0, median=3.0, Gini=0.728, top-10% share=60.0%

## Known key actors (from Morselli 2009) and their ranks

 node label     known_key_actor  degree_rank  strength_rank  betweenness_rank  betweenness_w_rank  eigenvector_rank  pagerank_rank  kcore_rank
    1    N1 hashish coordinator            1              1                 1                   1                 1              1           1
    3    N3  liaison/lieutenant            3              2                 5                   2                 2              2           1
   12   N12 cocaine coordinator            2              3                 2                   3                14              3           1
   76   N76      key trafficker            5              5                 4                   6                 4              5           1
   87   N87  financial investor            4              4                 3                   4                 5              4           1

## Robustness: LCC after removing top-ranked nodes

            strategy  lcc_at_5pct  lcc_at_10pct  k_to_lcc50  k_to_lcc20
              random     0.920545      0.853636          38          67
              degree     0.318182      0.054545           5           9
            strength     0.345455      0.236364           5          15
         betweenness     0.318182      0.181818           5           9
       betweenness_w     0.318182      0.181818           5          11
            pagerank     0.318182      0.172727           5          10
         eigenvector     0.481818      0.409091           5          15
               kcore     0.318182      0.054545           5           9
betweenness_adaptive     0.245455      0.045455           4           7
     degree_adaptive     0.318182      0.054545           5           8

## Phase statistics

 phase  nodes  directed_arcs  undirected_edges  density  components  lcc_frac  clustering  assortativity  mean_strength  new_nodes  retained_nodes  edge_jaccard_prev
     1     15             26                18    0.171           1     1.000       0.169         -0.648          7.867        NaN             NaN                NaN
     2     24             35                28    0.101           1     1.000       0.140         -0.570         10.000       11.0            13.0              0.353
     3     33             68                56    0.106           1     1.000       0.476         -0.432         17.091       13.0            20.0              0.273
     4     33             65                48    0.091           1     1.000       0.321         -0.445         27.636        8.0            25.0              0.387
     5     32             50                39    0.079           1     1.000       0.245         -0.513         10.125       10.0            22.0              0.318
     6     27             68                47    0.134           1     1.000       0.530         -0.593         49.481        5.0            22.0              0.387
     7     36             63                49    0.078           2     0.833       0.370         -0.476         21.111       14.0            22.0              0.391
     8     42             75                58    0.067           1     1.000       0.225         -0.532         15.952       17.0            25.0              0.338
     9     34             60                44    0.078           1     1.000       0.111         -0.378         18.647       12.0            22.0              0.308
    10     42             68                50    0.058           3     0.738       0.240         -0.379         22.762       23.0            19.0              0.253
    11     41             72                50    0.061           2     0.951       0.235         -0.412         17.317       16.0            25.0              0.266

## Betweenness rank stability across phases

            pair  common_nodes  spearman_betweenness  top5_overlap
  phase1->phase2            13                 0.845             5
  phase2->phase3            20                 0.205             2
  phase3->phase4            25                 0.301             3
  phase4->phase5            22                 0.571             2
  phase5->phase6            22                 0.621             3
  phase6->phase7            22                 0.804             5
  phase7->phase8            25                 0.559             3
  phase8->phase9            22                 0.628             4
 phase9->phase10            19                 0.416             3
phase10->phase11            25                 0.554             3

## Louvain (full, weighted): modularity=0.391, sizes=[48, 23, 22, 7, 4, 4, 2], N1 in C0, N12 in C1

- Nodes present in all 11 phases: 4; present in only 1 phase: 41; median phases present: 2.0