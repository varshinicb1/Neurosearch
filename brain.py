"""
ResearchBrain — A genuine neural knowledge system.

Architecture:
  Layer 1 — Sparse Representation  : TF-IDF (bag-of-words, sparse)
  Layer 2 — Semantic Compression   : Truncated SVD / LSA  →  N_NEURONS dimensions
             These ARE the "neurons": each one encodes a latent semantic concept.
  Layer 3 — Associative Memory     : Modern-Hopfield-style retrieval via GPU dot-products
  Layer 4 — Knowledge Graph        : Hebbian co-occurrence graph (concepts fire together → wire together)

Persistence: every ingest auto-saves to brain_data/
Continual learning: new papers extend the corpus; LSA is refit on full history →
  representations sharpen as more knowledge accumulates.
"""

import numpy as np
import torch
import networkx as nx
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
from sklearn.cluster import MiniBatchKMeans
from collections import Counter, defaultdict
import pickle, re, math
from pathlib import Path

BRAIN_DIR = Path("brain_data")
BRAIN_DIR.mkdir(exist_ok=True)

N_NEURONS  = 128   # LSA semantic dimensions = number of "neurons"
N_CLUSTERS = 8     # Topic clusters for coloring


class ResearchBrain:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        # --- Semantic tier (CPU) ---
        self.vectorizer = TfidfVectorizer(
            max_features=15000,
            stop_words='english',
            ngram_range=(1, 2),
            sublinear_tf=True,
            min_df=1
        )
        self.lsa = TruncatedSVD(n_components=N_NEURONS, random_state=42, n_iter=5)

        self.texts: list[str] = []
        self.paper_ids: list[str] = []
        self.embeddings: np.ndarray | None = None      # (N_papers, N_NEURONS)
        self.neuron_positions: list[list[float]] = []  # 3-D layout
        self.neuron_clusters: list[int] = []

        # --- Hebbian / graph tier ---
        self.graph = nx.Graph()
        self.concept_freq: Counter = Counter()
        self.hebbian: defaultdict = defaultdict(float)   # (c1,c2) → strength

        # --- Associative memory tier (GPU) ---
        self.memory_bank: torch.Tensor | None = None

        self._load()

    # ------------------------------------------------------------------ #
    #  Ingestion                                                           #
    # ------------------------------------------------------------------ #

    def ingest(self, text: str, paper_id: str) -> tuple[list[str], dict]:
        """Add a paper to the brain. Returns (top_concepts, firing_map)."""
        self.texts.append(text)
        self.paper_ids.append(paper_id)

        concepts = self._extract_concepts(text, top_k=30)

        # --- Update frequencies ---
        for c in concepts:
            self.concept_freq[c] += 1

        # --- Hebbian update: nearby concepts co-fire → strengthen bond ---
        window = 8
        for i, c1 in enumerate(concepts):
            for c2 in concepts[i + 1 : i + window]:
                key = tuple(sorted([c1, c2]))
                # Decay slightly so older associations fade
                self.hebbian[key] = self.hebbian[key] * 0.98 + 1.0

        # --- Knowledge graph ---
        for c in concepts:
            if c not in self.graph:
                self.graph.add_node(c, freq=0)
            self.graph.nodes[c]['freq'] = self.concept_freq[c]

        for key, w in self.hebbian.items():
            if key[0] in self.graph and key[1] in self.graph:
                self.graph.add_edge(key[0], key[1], weight=round(w, 3))

        # --- Refit LSA on full corpus ---
        self._refit()

        # --- Update GPU memory bank ---
        self._update_hopfield()

        # --- Compute firing pattern for this paper ---
        firing = self._compute_firing(text)

        self._save()
        return concepts[:15], firing

    # ------------------------------------------------------------------ #
    #  Recall                                                              #
    # ------------------------------------------------------------------ #

    def recall(self, query: str, top_k: int = 5) -> list[tuple[str, float]]:
        """Hopfield-style associative recall: find papers most similar to query."""
        if self.memory_bank is None or len(self.texts) < 2:
            return []
        try:
            vec = self.vectorizer.transform([query])
            q   = self.lsa.transform(vec)[0]
            q   = q / (np.linalg.norm(q) + 1e-8)
            qt  = torch.tensor(q, dtype=torch.float32, device=self.device)
            sims = torch.mv(self.memory_bank, qt)
            k    = min(top_k, len(self.paper_ids))
            top  = torch.topk(sims, k).indices.cpu().numpy()
            return [(self.paper_ids[i], float(sims[i])) for i in top]
        except Exception as e:
            print(f"Recall error: {e}")
            return []

    # ------------------------------------------------------------------ #
    #  Visualization data                                                  #
    # ------------------------------------------------------------------ #

    def get_graph_data(self, max_nodes: int = 120, max_edges: int = 250) -> dict:
        if len(self.graph.nodes) == 0:
            return {"nodes": [], "links": []}

        top_nodes = sorted(
            self.graph.nodes(data=True),
            key=lambda x: x[1].get('freq', 0),
            reverse=True
        )[:max_nodes]
        node_set = {n[0] for n in top_nodes}

        # PageRank for importance
        try:
            pr = nx.pagerank(self.graph.subgraph(node_set), weight='weight')
        except Exception:
            pr = {n: 1.0 for n in node_set}

        nodes = [
            {"id": n, "freq": data.get('freq', 1), "label": n,
             "pagerank": round(pr.get(n, 0.0) * 1000, 4)}
            for n, data in top_nodes
        ]

        links = []
        for u, v, data in self.graph.edges(data=True):
            if u in node_set and v in node_set:
                links.append({"source": u, "target": v,
                               "weight": float(data.get('weight', 1))})

        links = sorted(links, key=lambda x: x['weight'], reverse=True)[:max_edges]
        return {"nodes": nodes, "links": links}

    def get_neuron_data(self) -> dict:
        n = N_NEURONS if not hasattr(self.lsa, 'components_') else self.lsa.n_components

        # Compute or reuse spherical positions
        if len(self.neuron_positions) != n:
            self.neuron_positions = self._sphere_positions(n)
            self.neuron_clusters  = [0] * n

        neurons = [
            {"id": i,
             "x": float(self.neuron_positions[i][0]),
             "y": float(self.neuron_positions[i][1]),
             "z": float(self.neuron_positions[i][2]),
             "cluster": int(self.neuron_clusters[i]),
             "activation": 0.0}
            for i in range(n)
        ]

        connections = []
        if hasattr(self.lsa, 'components_'):
            try:
                comp = self.lsa.components_           # (n, vocab)
                corr = np.corrcoef(comp)
                for i in range(n):
                    for j in range(i + 1, n):
                        if abs(corr[i, j]) > 0.25:
                            connections.append({
                                "source": i, "target": j,
                                "strength": round(float(abs(corr[i, j])), 3)
                            })
            except Exception:
                pass

        return {"neurons": neurons, "connections": connections}

    # ------------------------------------------------------------------ #
    #  Internal helpers                                                    #
    # ------------------------------------------------------------------ #

    def _extract_concepts(self, text: str, top_k: int = 30) -> list[str]:
        STOP = {
            'the','and','for','are','but','not','you','all','can','been','has',
            'had','with','this','that','from','they','have','their','been','which',
            'were','also','into','more','than','when','there','about','these',
            'some','such','each','other','used','using','show','shows','based',
            'results','paper','method','approach','model','models','data','using',
            'propose','proposed','present','learning','neural','network','train',
        }
        words = re.findall(r'\b[a-zA-Z][a-zA-Z\-]{2,}\b', text.lower())
        words = [w for w in words if w not in STOP and len(w) > 3]
        freq  = Counter(words)

        # Also extract bigrams
        bigrams = []
        for i in range(len(words) - 1):
            bg = f"{words[i]} {words[i+1]}"
            if len(bg) < 30:
                bigrams.append(bg)
        bg_freq = Counter(bigrams)

        # Combine, prefer bigrams
        combined = {w: c * 1.5 for w, c in bg_freq.most_common(top_k // 2)}
        combined.update({w: c for w, c in freq.most_common(top_k)})
        return [w for w, _ in sorted(combined.items(), key=lambda x: -x[1])][:top_k]

    def _refit(self):
        if len(self.texts) < 2:
            return
        try:
            tfidf  = self.vectorizer.fit_transform(self.texts)
            n_comp = min(N_NEURONS, len(self.texts) - 1, tfidf.shape[1] - 1)
            if n_comp < 2:
                return
            self.lsa.n_components = n_comp
            emb = self.lsa.fit_transform(tfidf)
            self.embeddings = normalize(emb)

            # Re-cluster neurons
            if n_comp >= N_CLUSTERS:
                comp = self.lsa.components_
                km   = MiniBatchKMeans(n_clusters=N_CLUSTERS, random_state=42)
                self.neuron_clusters = km.fit_predict(comp).tolist()
                # Update 3-D positions (cluster-aware layout)
                self.neuron_positions = self._cluster_positions(n_comp, self.neuron_clusters)
            else:
                self.neuron_positions = self._sphere_positions(n_comp)
                self.neuron_clusters  = [0] * n_comp
        except Exception as e:
            print(f"Refit error: {e}")

    def _update_hopfield(self):
        if self.embeddings is not None:
            self.memory_bank = torch.tensor(
                self.embeddings, dtype=torch.float32
            ).to(self.device)

    def _compute_firing(self, text: str) -> dict:
        """Return {neuron_id: activation_value} for up to 40 neurons."""
        if self.embeddings is None or len(self.texts) < 2:
            return {i: float(np.random.rand() * 0.3) for i in range(20)}
        try:
            vec = self.vectorizer.transform([text])
            emb = self.lsa.transform(vec)[0]
            emb = emb / (np.linalg.norm(emb) + 1e-8)
            abs_vals = np.abs(emb)
            top_n    = min(40, len(emb))
            top_idx  = np.argsort(abs_vals)[-top_n:][::-1]
            return {int(i): round(float(abs_vals[i]), 4) for i in top_idx}
        except Exception as e:
            print(f"Firing error: {e}")
            return {}

    @staticmethod
    def _sphere_positions(n: int, radius: float = 6.0) -> list[list[float]]:
        """Fibonacci sphere arrangement."""
        positions = []
        phi = math.pi * (3.0 - math.sqrt(5.0))  # golden angle
        for i in range(n):
            y   = 1 - (i / max(n - 1, 1)) * 2
            r   = math.sqrt(max(0, 1 - y * y))
            th  = phi * i
            positions.append([
                round(radius * r * math.cos(th), 4),
                round(radius * y, 4),
                round(radius * r * math.sin(th), 4),
            ])
        return positions

    @staticmethod
    def _cluster_positions(n: int, clusters: list[int]) -> list[list[float]]:
        """Place neurons in cluster-aware 3-D layout (cluster centres on a ring)."""
        k        = max(clusters) + 1
        centres  = []
        R        = 5.0
        for c in range(k):
            angle = 2 * math.pi * c / k
            centres.append([R * math.cos(angle), 0.0, R * math.sin(angle)])

        positions = []
        cluster_counts = Counter(clusters)
        cluster_i = Counter()
        for i, cl in enumerate(clusters):
            cx, cy, cz = centres[cl]
            count = cluster_counts[cl]
            idx   = cluster_i[cl]
            cluster_i[cl] += 1
            # small sphere inside each cluster
            phi = math.pi * (3.0 - math.sqrt(5.0))
            y   = 1 - (idx / max(count - 1, 1)) * 2
            r   = math.sqrt(max(0, 1 - y * y))
            th  = phi * idx
            sr  = 1.8
            positions.append([
                round(cx + sr * r * math.cos(th), 4),
                round(cy + sr * y, 4),
                round(cz + sr * r * math.sin(th), 4),
            ])
        return positions

    # ------------------------------------------------------------------ #
    #  Persistence                                                         #
    # ------------------------------------------------------------------ #

    def _save(self):
        state = {
            'texts': self.texts,
            'paper_ids': self.paper_ids,
            'concept_freq': dict(self.concept_freq),
            'hebbian': dict(self.hebbian),
            'neuron_positions': self.neuron_positions,
            'neuron_clusters': self.neuron_clusters,
        }
        with open(BRAIN_DIR / 'state.pkl', 'wb') as f:
            pickle.dump(state, f)
        if self.embeddings is not None:
            np.save(BRAIN_DIR / 'embeddings.npy', self.embeddings)
        if hasattr(self.vectorizer, 'vocabulary_'):
            with open(BRAIN_DIR / 'vectorizer.pkl', 'wb') as f:
                pickle.dump(self.vectorizer, f)
        if hasattr(self.lsa, 'components_'):
            with open(BRAIN_DIR / 'lsa.pkl', 'wb') as f:
                pickle.dump(self.lsa, f)
        try:
            nx.write_graphml(self.graph, str(BRAIN_DIR / 'graph.graphml'))
        except Exception:
            pass

    def _load(self):
        p = BRAIN_DIR / 'state.pkl'
        if not p.exists():
            return
        try:
            with open(p, 'rb') as f:
                s = pickle.load(f)
            self.texts            = s['texts']
            self.paper_ids        = s['paper_ids']
            self.concept_freq     = Counter(s['concept_freq'])
            self.hebbian          = defaultdict(float, s['hebbian'])
            self.neuron_positions = s.get('neuron_positions', [])
            self.neuron_clusters  = s.get('neuron_clusters', [])
        except Exception as e:
            print(f"State load error: {e}")
            return

        ep = BRAIN_DIR / 'embeddings.npy'
        if ep.exists():
            self.embeddings = np.load(ep)

        vp = BRAIN_DIR / 'vectorizer.pkl'
        if vp.exists():
            with open(vp, 'rb') as f:
                self.vectorizer = pickle.load(f)

        lp = BRAIN_DIR / 'lsa.pkl'
        if lp.exists():
            with open(lp, 'rb') as f:
                self.lsa = pickle.load(f)

        gp = BRAIN_DIR / 'graph.graphml'
        if gp.exists():
            try:
                self.graph = nx.read_graphml(str(gp))
            except Exception:
                pass

        self._update_hopfield()
        print(f"🧠 Brain restored: {len(self.texts)} papers | "
              f"{len(self.concept_freq)} concepts | device={self.device}")
