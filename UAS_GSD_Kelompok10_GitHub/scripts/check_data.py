"""Cek integritas data: python scripts/check_data.py
Memastikan angka pada README/laporan cocok dengan berkas di data/."""
from pathlib import Path
import networkx as nx, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
G = nx.read_graphml(ROOT / "data/raw/Junyi-Prerequisites.graphml")
edges_raw = pd.read_csv(ROOT / "data/raw/edges.csv")
nodes_raw = pd.read_csv(ROOT / "data/raw/nodes_wiki.csv")
nodes_final = pd.read_csv(ROOT / "data/processed/nodes_final.csv")

loops = [(u, v) for u, v in G.edges() if u == v]
split = lambda x: [p.strip() for p in str(x).split(",") if p.strip()]
pairs = {(a, b) for s, t in zip(edges_raw.source, edges_raw.target) for a in split(s) for b in split(t) if a != b}
nodes = nodes_raw.loc[~nodes_raw.node_id.astype(str).str.contains(","), "node_id"]

checks = {
    "GraphML mentah: 1004 simpul": G.number_of_nodes() == 1004,
    "GraphML mentah: 740 busur": G.number_of_edges() == 740,
    "2 self-loop (dibuang di edges.csv, 738 baris)": len(loops) == 2 and len(edges_raw) == 738,
    "nodes_wiki.csv: 1004 baris": len(nodes_raw) == 1004,
    "Setelah simpul gabungan dipecah: 835 simpul": nodes.nunique() == 835,
    "Setelah simpul gabungan dipecah: 979 busur": len(pairs) == 979,
    "nodes_final.csv: 835 baris dengan kolom area": len(nodes_final) == 835 and "area" in nodes_final.columns,
    "Semua ujung busur ada di daftar simpul": all(a in set(nodes) and b in set(nodes) for a, b in pairs),
}
ok = True
for k, v in checks.items():
    print(("OK   " if v else "GAGAL"), k); ok &= bool(v)
raise SystemExit(0 if ok else 1)
