# tang

Execution as geometry. A phase-space tracer, a proof-based dependency injector, and a structural codec for Python.

---

## What it is

**attractor.py** wraps any Python execution in a physics engine. Every function call
becomes a point in a 16-dimensional feature space. From there you get free-energy
landscapes, Lyapunov spectra, Hamiltonian trajectories, causal attribution maps, and
Kuramoto phase coherence — all derived automatically from the call trace.

**inject.py** is a dependency injector where type resolution is backward proof search.
Constructing a value of type `T` is proving that `T` is inhabitable. Multiple valid
constructions are distinct proofs of the same theorem, ranked by an MDL-style cost.

**codec.py** is a structural encoder for byte sequences and text. It provides two
complementary transforms: Pascal lifting (a phase-driven binomial stencil codec) and
Markov + Haar + CF (character prediction, wavelet decomposition, continued-fraction
sparsification, and SVD-based cross-line decorrelation). It is a mathematical lens,
not a byte compressor — the representation is richer than the input, enabling semantic
similarity, lossy reconstruction at tunable quality, and algebraic manipulation in
coefficient space.

**relink.py** fixes broken local imports after file renames. It embeds each dead
import line together with its usage context, then ranks every project `.py` file by
cosine similarity to find the best replacement.

---

## Install

```sh
python -m venv .venv
source .venv/bin/activate
pip install numpy scipy scikit-learn matplotlib umap-learn typer
```

---

## inject — proof-based dependency injection

### The Curry–Howard bridge

| Type theory | inject.py |
|-------------|-----------|
| Proposition | A Python type |
| Proof | A constructed value |
| Inference rule | A registered provider (`@injectable`) |
| Proof search | `container.get(T)` |
| Multiple proofs | `container.enumerate_paths(T)` |
| Proof synthesis | `container.synthesize(signature)` |

### Semantic embedding

Every provider is embedded as a 256-dimensional vector using character bigram and
trigram hashing (no model weights):

$$
\text{vec}[h] \mathrel{+}= 1,\quad h = \mathrm{MD5}(\text{ngram}_i) \bmod 256
$$

$$
\hat{e} = \frac{\text{vec}}{\lVert\text{vec}\rVert_2}
$$

The query context is embedded the same way. Provider selection uses cosine similarity
(equal to dot product on unit vectors):

$$
\text{score}(p) = \hat{e}_{\text{context}} \cdot \hat{e}_p + 0.05\cdot\text{name\_score}(p)
$$

### Proof path cost

Each `ProofPath` is a complete derivation — one valid way to construct type $T$. Its
cost mirrors the MDL free-energy objective in the lifting codec:

$$
\boxed{\text{cost}(\pi) = \text{depth}(\pi) - \tfrac{1}{2}\,\text{score}(\pi)}
$$

where $\text{depth}$ counts construction steps (proof complexity) and $\text{score}$
is the cumulative cosine similarity across all provider selections (semantic fit).
Lower cost is preferred: short proofs that match context well.

### Quick start

```python
from inject import tang, Container
from dataclasses import dataclass

@tang
def db_url() -> str:
    "Postgres connection URL for the main cluster."
    return "postgres://localhost/mydb"

@tang
def worker_count() -> int:
    "Number of parallel workers."
    return 4

@tang
@dataclass
class Connection:
    "Database connection — url and pool size."
    url: str
    worker_count: int

c = Container()
conn = c.get(Connection)
# Connection(url='postgres://localhost/mydb', worker_count=4)
```

### Multiple proofs of the same type

```python
@injectable
def fast_report(data: RawData) -> Report:
    "Fast lightweight summary. No validation."
    ...

@injectable
def rich_report(data: RawData, schema: Schema) -> Report:
    "Rich validated report. Full schema inspection."
    ...

paths = c.enumerate_paths(Report)
# [1] fast_report   depth=1  score=0.496  cost=+0.752
# [2] rich_report   depth=1  score=0.578  cost=+0.711

c.context("rich validated schema type-checked")
paths = c.enumerate_paths(Report)
# rich_report now ranked first  cost=+0.510
```

### Synthesis from a signature alone

The signature is the theorem statement. Registered providers are the axioms.
The synthesized callable is the proof.

```python
process = c.synthesize(
    """
    def process(items: list, n: int) -> list:
        "Deduplicate, sort, take the top n items, then uppercase."
    """,
    tests=[({"items": ["b", "a", "a", "c"], "n": 2}, ["A", "B"])],
)
# Synthesized 'process' (1 test passed).
```

Backward proof chain assembled automatically:

$$
\underbrace{\text{list}}_{\text{seeded}}
\xrightarrow{\text{dedupe}}
\text{Deduped}
\xrightarrow{\text{sort}}
\text{Sorted}
\xrightarrow{\text{filter}(n)}
\text{Filtered}
\xrightarrow{\text{uppercase}}
\underbrace{\text{list}}_{\text{goal}}
$$

---

## attractor — phase-space execution tracing

### Feature encoding

Each function call produces a 16-dimensional feature vector from four orthogonal views:

| View | Dims | Features |
|------|------|----------|
| struct | 4 | depth, local count, log-duration, call index |
| source | 4 | PCA of 256-dim n-gram hash of function source |
| temporal | 4 | call order, depth delta, visit rank, inter-call gap |
| arg | 4 | arg count, value mean, value std, type diversity |

### Mechanics

**Kinetic energy** of a call frame (mass = depth + 1, velocity = displacement from parent):

$$
K_i = \tfrac{1}{2}\,m_i\,\lVert\mathbf{v}_i\rVert^2
$$

**Potential energy** from kernel density estimation over the 2D PCA projection:

$$
U(\mathbf{x}) = -\log \hat{\rho}(\mathbf{x})
$$

**Hamiltonian** (total execution energy):

$$
H_i = K_i + U(\mathbf{x}_i)
$$

Spikes in $H$ mark phase transitions — moments where the execution enters a new attractor basin.

### Lyapunov exponent

Local divergence rate for frame $i$, measured against sibling frames:

$$
\lambda_i = \log\!\left(\frac{\bar{d}_{\text{sibling}}(i)}{d_{\text{birth}}(i) + \varepsilon}\right)
$$

- $\lambda > 0$: trajectories diverge — frame is near a separatrix (unstable)
- $\lambda < 0$: trajectories converge — frame is deep in a basin (stable)
- $\lambda \approx 0$: neutral

### Causal attribution

Credit is propagated backward through the call tree, seeded by the Hamiltonian signal:

$$
A_i = H_i + \sum_{j:\,\text{parent}(j)=i} w_{ij}\,A_j,
\qquad
w_{ij} = \frac{H_i}{H_{\max}}\cdot\lambda_i
$$

High $A_i$ marks execution hotspots where small perturbations have large downstream effects.

### Kuramoto phase synchronisation

Phase angle of frame $i$ relative to its function's basin centroid:

$$
\theta_i = \operatorname{atan2}(y_i - c_y,\; x_i - c_x)
$$

The order parameter tracks global coherence over time:

$$
r(t) = \left\lvert\frac{1}{N(t)}\sum_{j \le t} e^{i\theta_j}\right\rvert \in [0,\,1]
$$

$r \to 1$: all sub-computations phase-locked. $r \to 0$: incoherent.

### Joint criticality index

A "lightning-bolt" detector — fires when density, attribution, and phase coherence
all peak simultaneously:

$$
C(t) = \bigl(\rho_{\text{norm}}(t)\cdot A_{\text{norm}}(t)\cdot r_{\text{window}}(t)\bigr)^{1/3}
$$

### Free energy and basin model

At temperature $T$, each function class defines a Gaussian potential well centred at
its centroid $\mathbf{c}_f$:

$$
V_f(\mathbf{x}) = -m_f\exp\!\left(-\frac{\lVert\mathbf{x}-\mathbf{c}_f\rVert^2}{2T_f}\right)
$$

The free energy at temperature $T$ is:

$$
F(\mathbf{x};\,T) = U(\mathbf{x}) - T\,S(\mathbf{x})
$$

where $S$ is the local entropy (spread of the density). Basins merge and split as
$T$ varies, tracing the bifurcation diagram.

### p-adic distance

Structural similarity measured through the call tree. For frames $i,j$ with lowest
common ancestor at depth $d_{\text{LCA}}$:

$$
d_p(i,j) = p^{-(d_{\text{LCA}}(i,j)+1)}
$$

By Kummer's theorem $d_{\text{LCA}} + 1$ equals the number of carries when adding the
branch lengths in base $p$ — so the p-adic metric and Pascal carry structure are
the same object viewed differently.

### Quick start

```python
from attractor import PhaseTrace, trace

pt = PhaseTrace()

@trace()
def fib(n):
    return n if n < 2 else fib(n-1) + fib(n-2)

with pt.session():
    fib(10)

pt.plot_free_energy(T=1.0, out="free_energy.png")
pt.plot_phase_sync(out="phase_sync.png")
pt.plot_hamiltonian(out="hamiltonian.png")
```

### Gallery

**Function clusters in phase space** (UMAP of 16-dim call vectors)

![Function clusters in phase space](trace_fn_umap.png)

**Free energy landscape** — $U(\mathbf{x}) = -\log\hat{\rho}(\mathbf{x})$

![Free energy landscape](trace_free_energy_warm.png)

**Hamiltonian trajectory** — $H = K + U$ over execution time

![Hamiltonian over execution time](trace_hamiltonian.png)

**Phase synchronisation** — Kuramoto $r(t)$

![Kuramoto phase coherence](trace_phase_sync.png)

**Bifurcation diagram** — basin merging as temperature rises

![Basin bifurcation](trace_bifurcation.png)

---

## codec — Pascal lifting codec

### Forward-difference operator

Depth-$d$ binomial stencil over a discrete signal $f$:

$$
\Delta^d f(x) = \sum_{k=0}^{d} (-1)^{d-k}\binom{d}{k}f(x+k)
$$

This is simultaneously a finite-difference approximation to $f^{(d)}$ and the
prediction kernel used at lifting depth $d$.

### Depth-indexed equivalence

Two signals are equivalent at depth $d$ around $x_0$ when all differences up to
order $d$ agree:

$$
f \approx_d g \;\iff\; \Delta^j f(x_0) = \Delta^j g(x_0)\quad\forall\, j \le d
$$

Shallow depth preserves only linear (tangent) structure; increasing $d$ exposes
curvature, carry-driven modular symmetry, and higher-order interactions.

### Pascal mod $p$ and Kummer carries

By **Lucas' theorem**, $\binom{n}{k} \bmod p$ is determined digit-wise from the
base-$p$ expansions of $n$ and $k$.

By **Kummer's theorem**, the $p$-adic valuation of the binomial coefficient equals
the number of carries when adding $k$ and $(n-k)$ in base $p$:

$$
v_p\!\left(\binom{n}{k}\right) = \text{carries}(k,\,n-k;\,\text{base }p)
$$

codec.py uses $p = 2$ with modulus 8 ($= 2^3$), so the phase $\phi \in \mathbb{Z}/8\mathbb{Z}$
tracks exactly which carry-tier of the Pascal triangle is active.

### DP schedule solver

The solver searches for the minimum-cost lifting schedule over state
$(t,\,k,\,\phi,\,\text{op})$:

$$
\text{cost}(t) = w_{\text{fit}}\,R + w_\phi\,\mathbf{1}[\Delta\phi \ne 0]
               + w_s\,\mathbf{1}[\text{op changed}] + w_p
$$

where $R = \log_2(|\text{residual}|+1)$ is the bit-cost of encoding the lifting
residual at the chosen stencil, and $\phi$ advances as:

$$
\phi \;\leftarrow\; (\phi + \Delta\phi) \bmod 8
$$

### MDL binding affinity

Synergy between two codec atoms $a, b$:

$$
\Delta(a,b) = C(a) + C(b) - C(a \cup b)
$$

The full free-energy objective over a configuration $S$:

$$
F(S;\,T) = C(S) - \lambda\!\sum_{(a,b)\in E(S)}\!\Delta(a,b) + H(S)
$$

Minimising $F$ balances description length against binding energy — exactly the
same form as the inject.py proof-path cost.

---

## codec — Markov + Haar + continued fractions

### Markov prediction residual

A context-order-$m$ Markov model predicts the next byte. The residual is the
sparse signal that gets wavelet-compressed:

$$
r_i = x_i - \hat{x}_i,\qquad \hat{x}_i = \operatorname*{argmax}_b\,\#\{x_i=b \mid x_{i-m}\cdots x_{i-1}\}
$$

### Haar wavelet (single level)

$$
a_i = \frac{s_{2i}+s_{2i+1}}{2},\qquad d_i = \frac{s_{2i}-s_{2i+1}}{2}
$$

Multi-level transform applies this recursively to the averages, producing a
dyadic decomposition. Small detail coefficients are zeroed (lossy step).

### Continued fraction encoding

Non-zero wavelet coefficients are stored as partial continued fractions:

$$
x = a_0 + \cfrac{1}{a_1 + \cfrac{1}{a_2 + \cdots}},\qquad a_i = \lfloor x_i \rfloor,\quad x_{i+1} = \frac{1}{x_i - a_i}
$$

This gives compact rational approximations with controllable depth.

---

## Codec improvements

Three improvements built from other modules in this repo.

### A — Adaptive CF depth

Rather than assigning every wavelet coefficient the same `cf_depth` terms, the
depth is set from CF approximation theory using the golden ratio $\varphi$:

$$
\text{depth}(c) = \max\!\left(1,\;\left\lfloor \frac{\ln(1+|c|)}{\ln\varphi} \right\rfloor + 1\right)
$$

Small coefficients (near zero) use 1–2 terms; large ones use proportionally
more. For typical Markov residuals this saves **8–26% CF terms** vs fixed depth.

```python
compress_string(s, cf_depth=5)            # adaptive on by default
compress_string(s, cf_depth=5, adaptive_cf=False)  # fixed depth
```

### B — Embedding-based nearest-line prediction

Source code has massive cross-line redundancy (similar function signatures,
repeated imports). `compress_file_lines()` embeds each line as a character
$n$-gram feature vector (from `stack_field.embed`) and finds the most similar
previous line. The current line is stored as a byte-delta residual relative to
that reference — typically much sparser than the raw ordinals.

$$
\hat{\ell}_i = \ell_j,\quad j = \operatorname*{argmax}_{k < i}\,\cos(\mathbf{e}_i, \mathbf{e}_k),\qquad r_{ij} = \ell_i \ominus \ell_j \pmod{256}
$$

Lines without a good neighbour (cosine below `embed_threshold`) fall back to
the standard Markov predictor.

### C — Conjugate-geometry SVD

A source file is a $(L \times C)$ ordinal matrix. Zero-padding (positions
beyond each line's end) is **conjugate geometry** — it must not bias the SVD
basis. The active mask $W_{ij} = \mathbf{1}[j < |\ell_i|]$ excludes padding
from both the column means and the factorisation:

$$
\mu_j = \frac{\sum_i M_{ij} W_{ij}}{\sum_i W_{ij}},\qquad
\widetilde{M} = (M - \mu) \odot W,\qquad
\widetilde{M} \approx U_k \Sigma_k V_k^\top
$$

Only the residual $R_i = \widetilde{M}_i - (U_k \Sigma_k V_k^\top)_i$ within
the actual line length is Haar+CF encoded. Padding positions are
**reintegrated from the conjugate** at decode time (line lengths are stored).

```sh
python codec.py svd-compress demos/proofs.py --rank 8 --threshold 0.5
# → CF-term reduction: 50.5%  (3765 terms vs 7603 raw)
```

---

## relink — fix broken imports after file renames

```sh
python relink.py               # scan cwd, prompt per fix
python relink.py path/to/proj  # scan a specific directory
python relink.py -y            # apply all without prompting
python relink.py -n 5          # show top 5 candidates per import
```

**How it works:** when you rename a module (e.g. `tang.py → codec.py`), imports in
other files break. `relink.py` finds every import whose module file no longer exists,
embeds the import line together with all lines that reference the imported symbols
using character n-gram feature hashing, then ranks every local `.py` file by cosine
similarity to find the most likely replacement.

```
$ echo "from tang import compress_string" > broken.py
$ python relink.py .
  broken.py:1  from tang import compress_string
    [0.525] codec.py ← best match
    [0.474] demos/proofs.py
    [0.448] demos/dbparts.py

$ python relink.py -y
  ✓ broken.py:1  tang → codec
```

---

## Demos

```sh
make test          # run all three demos
make images        # regenerate all PNG outputs  (python attractor.py)
make hooks         # install the pre-commit image hook
```

| Demo | What it shows |
|------|---------------|
| `demos/dbparts.py` | `str + int` primitives compose through a type chain to `DatabaseSession`; two distinct proof paths discovered |
| `demos/proofs.py` | Three `Report` derivations ranked by cost; semantic context re-ranks them at query time |
| `demos/heredoc.py` | Signature-only heredoc: implementation assembled from registered primitives, all tests pass with no body written |

Each demo is a self-contained executable (`chmod +x`, `#!.venv/bin/python`).
