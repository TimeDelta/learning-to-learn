rules 12 (valid 10), training rules 10, held out 2; data built in 26 CPU s
  training graph sizes (nodes): [17, 45, 20, 13, 20, 44, 26, 26, 45, 15] | edge decisions 4275 | true edges 198
trained 200 epochs = 200 optimizer steps in 359 CPU s; loss terms [adj, attr, kl*w, fit*w] epoch 1 [0.2677, 4.1852, 0.0099, 47.2138], 100 [0.1012, 3.2581, 1.2144, 0.7683], 200 [0.0968, 3.223, 0.5388, 0.5425]; prunes [(22, 15), (34, 14), (42, 13), (49, 12), (55, 11), (60, 11), (65, 11), (70, 11), (75, 11), (80, 11), (87, 11), (93, 11), (99, 11), (104, 11), (111, 11), (120, 11), (131, 11), (142, 11), (172, 11), (183, 11), (188, 11), (194, 11)]
script's reconstruction row: readable 10/10, same structure 0 of 10 (README: 0 of 10), mean repairs 15.4 (README: 15.4)
  [ten training rules after 200 steps]
    teacher-forced from latent mean: stop acc 0.9644 (true stops found 0/10), type acc 0.7048 (191/271), edge acc 0.9537 (true-edge recall 0/198), attr-name acc 1.0 (445/445; tokens supervised 445/837), value MAE 0.7727170905774922 MSE 1.0565809314931993 (n=254)
    graphs with every teacher-forced decision right: {'types': 0, 'edges': 0, 'stops': 0}; posterior-sample TF acc: {'stop_acc': 0.9644128113879004, 'type_acc': 0.7047970479704797, 'edge_acc': 0.9536842105263158}
    sampled decodes: exact types+edges 0/30, node count right 1/30, readable 30/30, same structure 0/30, same rule 3 decimals 0, 1 decimal 0
    greedy: exact 0/10, same structure 0/10, deterministic True
    latent: active dims 11, mean distance between means 0.4340360462665558, min 0.0015975851565599442, |posterior std| 1.113; replica-vs-decoder loss gap 2.00e-05
    repairs over readable sampled decodes: {'second claim on an output slot made hidden': 30, 'missing state output added as constant zero': 90, 'weight node without a source or a target dropped': 465, 'direct edge read as weight 1': 18}
    rule0_17n: types 14/17, edges 128/136 (true edges found 0/8), true stop found False, P(count and edges right) 4.15e-11, sampled exact 0/3
    rule1_45n: types 29/45, edges 948/990 (true edges found 0/42), true stop found False, P(count and edges right) 6.77e-64, sampled exact 0/3
    rule2_20n: types 16/20, edges 178/190 (true edges found 0/12), true stop found False, P(count and edges right) 5.33e-16, sampled exact 0/3
    rule3_13n: types 9/13, edges 76/78 (true edges found 0/2), true stop found False, P(count and edges right) 2.92e-05, sampled exact 0/3
    rule4_20n: types 16/20, edges 178/190 (true edges found 0/12), true stop found False, P(count and edges right) 5.39e-15, sampled exact 0/3
    rule5_44n: types 28/44, edges 906/946 (true edges found 0/40), true stop found False, P(count and edges right) 1.88e-60, sampled exact 0/3
    rule6_26n: types 19/26, edges 307/325 (true edges found 0/18), true stop found False, P(count and edges right) 1.02e-22, sampled exact 0/3
    rule7_26n: types 19/26, edges 307/325 (true edges found 0/18), true stop found False, P(count and edges right) 1.01e-22, sampled exact 0/3
    rule8_45n: types 29/45, edges 948/990 (true edges found 0/42), true stop found False, P(count and edges right) 2.35e-63, sampled exact 0/3
    rule9_15n: types 12/15, edges 101/105 (true edges found 0/4), true stop found False, P(count and edges right) 4e-06, sampled exact 0/3
latent-blind baselines: per-position majority node type 204/271 = 0.7528; 'no edge' 4077/4275 = 0.9537; 'never stop' 271/281 = 0.9644
total 387 CPU s
