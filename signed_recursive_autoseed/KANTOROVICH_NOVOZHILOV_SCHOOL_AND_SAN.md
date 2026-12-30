# Reading Kantorovich & the Kantorovich-Novozhilov Mathematical Economics School (ЦЭМИ / СОФЭ / Новосибирск / Киев) for Self-Abstracting Networks

A primary-literature synthesis (Russian & English) connecting the classical Kantorovich-Novozhilov optimal-planning school (**Канторович, Новожилов, Немчинов, Лурье, Дудкин, Ершов, Вахутинский, Пугачёв, Гольштейн, Третьяков, Волконский, Макаров, Рубинов, Глушков**) directly to the architecture and next algorithmic leaps of **Self-Abstracting Networks (SAN / H-ASA)**.

---

## 1. Key Primary Works & Exact Russian Concepts

### 1.1 Л. В. Канторович (L. V. Kantorovich, 1912–1986)
- **Primary works:**
  - *«Математические методы организации и планирования производства»* (Изд-во ЛГУ, 1939) — birth of linear programming and **«разрешающие множители»** (*resolving multipliers*).
  - *«О перемещении масс»* (ДАН СССР, 1942) & Kantorovich–Rubinstein (1957/1958) — optimal transport duality.
  - *«Экономический расчёт наилучшего использования ресурсов»* (Изд-во АН СССР, 1959) — **«объективно обусловленные оценки» (о.о.о.)** (*objectively determined valuations*, shadow prices), **«прокатные оценки»** (*rental valuations* of scarce equipment/capacity), and **«норма эффективности»** (*norm of effectiveness* / intertemporal discount rate).
- **Direct SAN implication:**
  - Beyond scalar prior-vs-real mixing $\alpha^*$, Kantorovich's **прокатные оценки** treat every active slot in a crystal's Kraft-MDL capacity budget as a scarce machine whose shadow price is the marginal gain of the *weakest active rule*. A new feature enters only if its marginal value beats the live rental price of the displaced capacity.

### 1.2 В. В. Новожилов (V. V. Novozhilov, 1892–1970)
- **Primary work:** *«Проблемы измерения затрат и результатов при оптимальном планировании»* (М.: Экономика, 1967).
- **Core concepts:** **«дифференциальные затраты»** (*differential costs*) and **«затраты обратной связи»** (*feedback costs* — opportunity costs imposed on *other* sectors when one sector claims a scarce resource):
  $$\text{Полные (дифференциальные) затраты} = \text{Прямые затраты} + \text{Затраты обратной связи}.$$
- **Direct SAN implication (the exact "No 8.888... = 9" law!):**
  - Promoting a shared abstraction across contexts carries two costs: (a) **direct coding cost** ($\tau_{\text{Kraft}}$), and (b) **Novozhilov feedback cost** — the exact accuracy degradation inflicted on *other* contexts forced into that equivalence class. Explicitly pricing **затраты обратной связи** per context tells the abstractor precisely which contexts can merge and which must stay split.

### 1.3 Л. М. Дудкин, Э. Б. Ершов, И. Я. Вахутинский & В. Ф. Пугачёв (1965–1979) — «Итеративное агрегирование»
- **Primary works:**
  - Л. М. Дудкин, Э. Б. Ершов, *«Межотраслевой баланс и материальные балансы отдельных продуктов»* («Плановое хозяйство», 1965).
  - *«Итеративное агрегирование и его применение в планировании»* / Под ред. Л. М. Дудкина (М.: Экономика, 1979); I. Ya. Vakhutinsky, L. M. Dudkin, A. A. Ryvkin (*Econometrica*, 1979).
  - В. Ф. Пугачёв, *«Оптимизация планирования (теоретические проблемы)»* (1968); Пугачёв, Мартынов, Медницкий, Пителин, *«Многоступенчатая оптимизация с локальным критерием общего вида»* («Экономика и математические методы», 1972, т. VIII, вып. 5).
- **Core mechanism (Iterative Aggregation–Disaggregation, IAD):**
  Given high-dimensional detailed balance $X = A X + Y$ and aggregation/disaggregation maps $P$ ($m \times n$) and $Q^{(s)}$ ($n \times m$):
  1. **Aggregate upward** ($X_{\text{agg}}^{(s)} = P X^{(s)}$) with live weights $Q^{(s)}$.
  2. **Solve the cheap coarse macro problem** at level $m \ll n$.
  3. **Disaggregate back down** ($X^{(s)} \approx Q^{(s)} X_{\text{agg}}^{(s)}$) into the exact fine space.
  4. **Compute the exact fine-grained discrepancy («вектор невязки»):** $\Delta Y^{(s)} = Y - (I - A) X^{(s)}$.
  5. **Update $Q^{(s+1)}$ and iterate on the невязка** until macro and micro agree!
- **Direct SAN implication (BIGGEST ARCHITECTURAL LEAP!):**
  - Classic one-shot abstraction (`k-mer -> PWM -> global summary`) **permanently destroys particulars** and creates irreversible `"8.888... = 9"` distortion.
  - **Dudkin–Ershov IAD** keeps `P` (upward abstraction) and `Q^{(s)}` (live disaggregation weights) in a **closed reversible loop** driven by the fine-grained **невязка** (`residual`). Whenever an aggregate's internal **невязка** refuses to vanish, the group has non-proportional shadow prices and **must be disaggregated/split**!
  - Meanwhile, **Pugachev's «аппроксимационная схема»** + **«локальный критерий»** is the exact mathematical blueprint for H-ASA Tier 0 ↔ Tier 2 delegation: each specialist sends a compact local hyperplane summary upward, receives updated global **о.о.о.**, and refines locally only at the active boundary.

### 1.4 Е. Г. Гольштейн & Н. В. Третьяков (1974, 1989) + В. А. Волконский
- **Primary work:** Е. Г. Гольштейн, Н. В. Третьяков, *«Модифицированные функции Лагранжа. Теория и методы оптимизации»* (М.: Наука, 1989); В. А. Волконский (ЦЭМИ, 1963–1989) — game-theoretic & iterative decomposition.
- **Core insight:** Pure linear Kantorovich shadow prices (**о.о.о.**) oscillate on **non-strictly convex / piecewise-linear / degenerate plateau** problems (bang-bang switching between tied discrete bases!). Adding a quadratic proximal/augmented Lagrangian term (**модифицированная функция Лагранжа**) strictly stabilizes saddle points and guarantees convergence of decentralized decomposition.
- **Direct SAN implication:** Solves plateau oscillation when correlated discrete motifs or sibling contexts compete along a flat CMI / Kraft boundary!

### 1.5 В. С. Немчинов (1962) & А. Л. Лурье (1964, 1973)
- **В. С. Немчинов** (*«Экономико-математические методы и модели»*, 1962) — **«хозрасчётная система планирования»**: centralized normative shadow prices (**о.о.о.**) paired with autonomous local enterprise accountability — the exact economic cousin of H-ASA *Auftragstaktik*.
- **А. Л. Лурье** (*«О математических методах решения задач на оптимум»*, 1964; *«Экономический анализ моделей планирования»*, 1973) — **«алгоритм разрешающих слагаемых»** (additive potentials zeroing transport **невязки**) and **«дифференциально-рентные оценки»**.

### 1.6 В. Л. Макаров & А. М. Рубинов (1973) + В. М. Глушков (1975, ОГАС)
- **В. Л. Макаров, А. М. Рубинов** (*«Математическая теория экономической динамики и равновесия»*, 1973) — **«магистральные теоремы»** (turnpike theorems via superlinear point-to-set maps): long-horizon optimal paths hug the invariant **магистраль** (backbone) regardless of boundary noise.
- **В. М. Глушков** (*«Макроэкономические модели и принципы построения ОГАС»*, 1975; ДИСПЛАН) — **«модели с обновляемыми технологиями»**: static technology matrices become obsolete; the planner must continuously admit *newly invented technology columns* (exact match to our **Confounder-Guarded Neural Pioneer** proposing brand-new symbolic columns into the Kraft-gated ASA Crystal!).

---

## 2. Three Concrete Next Algorithms Directly Inspired by This School

1. **Dudkin–Ershov Iterative Aggregation–Disaggregation (IAD) Self-Abstractor:**
   Replace one-shot upward abstraction with an iterative `(P, Q^{(s)})` loop where coarse abstractions are disaggregated back to particulars at every step, fine-grained **невязки** drive weight updates, and any aggregate with persistent internal **невязка** automatically splits (strictly eliminating `"8.888... = 9"`).
2. **Novozhilov Feedback-Cost («Затраты обратной связи») Multi-Context Gate:**
   Upgrade binary worst-group rejection to an explicit per-context feedback-cost matrix $C_{\text{fb}}(f, c)$ measuring how much adding or coarsening feature $f$ harms every other context $c'$, automatically partitioning contexts into non-interfering equivalence clusters.
3. **Gol'shtein–Tret'yakov Modified Lagrangian (Proximal) Crystal Stabilization:**
   Add a small proximal/augmented stabilization penalty to iterative Layer-Cake / Kantorovich shadow-price updates so degenerate motif plateaus converge monotonically without bang-bang oscillation.
