"""Exploratory Network Analysis (ENA) pada graf prasyarat Junyi.
Jalankan dari mana saja: python scripts/ena.py  ->  results/ena.json, results/graph_stats.npz
"""
import json
from pathlib import Path
import numpy as np, pandas as pd, networkx as nx
from scipy import stats
ROOT = Path(__file__).resolve().parents[1]
nodes = pd.read_csv(ROOT / "data/processed/nodes_final.csv"); names = nodes["name"].tolist(); N = len(names); idx = {n: i for i, n in enumerate(names)}
area = nodes["area"].tolist()
er = pd.read_csv(ROOT / "data/raw/edges.csv")
sp = lambda x: [p.strip() for p in str(x).split(",") if p.strip()]
E = sorted({(idx[a], idx[b]) for s, t in zip(er.source, er.target) for a in sp(s) for b in sp(t) if a != b})
G = nx.DiGraph(); G.add_nodes_from(range(N)); G.add_edges_from(E); U = G.to_undirected()
M = G.number_of_edges(); out = {}
out["nodes"], out["edges"] = N, M
out["density_pct"] = M / (N * (N - 1)) * 100
out["pairs_directed"] = N * (N - 1); out["neg_ratio"] = (N * (N - 1) - M) / M
deg = np.array([U.degree(i) for i in range(N)]); indeg = np.array([G.in_degree(i) for i in range(N)]); outdeg = np.array([G.out_degree(i) for i in range(N)])
out.update(deg_mean=deg.mean(), deg_median=float(np.median(deg)), deg_max=int(deg.max()), deg_skew=float(stats.skew(deg)),
           out_max=int(outdeg.max()), in_max=int(indeg.max()), isolated=int((deg == 0).sum()), deg_le1_pct=(deg <= 1).mean() * 100,
           in_eq1_of_withprereq=int((indeg == 1).sum()), withprereq=int((indeg > 0).sum()), roots=int(((indeg == 0) & (outdeg > 0)).sum()), leaves=int(((outdeg == 0) & (indeg > 0)).sum()))
q1, q3 = np.percentile(deg, [25, 75]); out["iqr_upper"] = q3 + 1.5 * (q3 - q1); out["iqr_outliers"] = int((deg > out["iqr_upper"]).sum())
cc = sorted(nx.connected_components(U), key=len, reverse=True); out["weak_components"] = len(cc); out["largest_cc"] = len(cc[0]); out["largest_cc_pct"] = len(cc[0]) / N * 100
scc = [c for c in nx.strongly_connected_components(G) if len(c) > 1]; out["scc_nontrivial"] = [[names[i] for i in c] for c in scc]
C = nx.condensation(G); out["longest_path_edges_condensed"] = nx.dag_longest_path_length(C)
out["clustering_avg"] = nx.average_clustering(U); out["transitivity"] = nx.transitivity(U)
out["assortativity_deg"] = nx.degree_assortativity_coefficient(U)
out["reciprocity"] = nx.reciprocity(G)
red = sum(1 for u, v in E if any(nx.has_path(G, w, v) for w in G.successors(u) if w != v and (w != u)))
out["redundant_edges_approx"] = int(red)
# sentralitas
pr = nx.pagerank(G, alpha=0.85); bt = nx.betweenness_centrality(G, normalized=True)
top = lambda d, k=10: [(names[i], round(v, 4)) for i, v in sorted(d.items(), key=lambda x: -x[1])[:k]]
out["top_pagerank"] = top(pr); out["top_betweenness"] = top(bt)
out["top_outdeg"] = [(names[i], int(outdeg[i])) for i in np.argsort(-outdeg)[:5]]; out["top_indeg"] = [(names[i], int(indeg[i])) for i in np.argsort(-indeg)[:5]]
# heterophily berdasarkan area (aturan kata kunci)
known = [a != "lainnya" for a in area]
both = [(u, v) for u, v in E if known[u] and known[v]]
same = sum(1 for u, v in both if area[u] == area[v])
out["edges_both_known"] = len(both); out["homophily_pct"] = same / len(both) * 100; out["heterophily_pct"] = 100 - out["homophily_pct"]
out["nodes_unknown_area"] = int(sum(1 for k in known if not k))
ac = pd.Series(area).value_counts(); out["n_areas_known"] = int((ac.index != "lainnya").sum()); out["area_top5"] = ac.head(5).to_dict()
cross = pd.Series([(area[u], area[v]) for u, v in both if area[u] != area[v]]).value_counts().head(5); out["top_cross_area"] = {f"{a} -> {b}": int(c) for (a, b), c in cross.items()}
json.dump(out, open(ROOT / "results/ena.json", "w"), indent=1, ensure_ascii=False, default=str)
for k, v in out.items(): print(k, ":", v if not isinstance(v, float) else round(v, 4))
np.savez(ROOT / "results/graph_stats.npz", E=np.array(E), deg=deg, indeg=indeg, outdeg=outdeg)
