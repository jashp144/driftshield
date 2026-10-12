# Architecture Specification: DriftShield

## 1. System Topology & Design Principles

`driftshield` is designed according to clean architectural principles with strict separation between data ingestion, statistical calculation, alerting heuristics, and serialization:

- **Mathematical Soundness & Integrity**: Zero approximation shortcuts, zero mock returns. All metrics evaluate genuine distribution distances.
- **Fail-Safe Fault Isolation**: Invalid, sparse, or singular individual feature distributions (e.g. all NaNs, zero variance constants) never crash the overall dataset profiling pipeline; they degrade gracefully to documented edge-case results.
- **Decoupled Architecture**: Algorithmic evaluators inherit from `BaseDriftMetric` and have no dependency on UI or serialization engines.

```
+-------------------------------------------------------------------------------+
|                               DriftShield Topology                            |
+-------------------------------------------------------------------------------+
|                                                                               |
|   +-----------------------------------------------------------------------+   |
|   |                      Validation & Cleansing Layer                     |   |
|   |         (clean_numeric_array, align_categorical_distributions)         |   |
|   +-----------------------------------------------------------------------+   |
|                                       |                                       |
|                                       v                                       |
|   +-----------------------------------------------------------------------+   |
|   |                     Algorithmic Evaluation Layer                      |   |
|   |   +--------------------+  +--------------------+  +---------------+   |   |
|   |   |  Numerical Metrics |  | Categorical Metrics|  | Multivariate  |   |   |
|   |   |  - KS-Test         |  | - Chi-Square       |  | - MMD (RBF)   |   |   |
|   |   |  - PSI             |  | - Jensen-Shannon   |  | - Permutation |   |   |
|   |   |  - Wasserstein     |  | - Categorical PSI  |  |   p-values    |   |   |
|   |   |  - Mean/Std Shift  |  |                    |  |               |   |   |
|   |   +--------------------+  +--------------------+  +---------------+   |   |
|   +-----------------------------------------------------------------------+   |
|                                       |                                       |
|                                       v                                       |
|   +-----------------------------------------------------------------------+   |
|   |                     Monitoring & Alerting Layer                       |   |
|   |          (ContinuousModelMonitor, Severity Scoring Engine)            |   |
|   +-----------------------------------------------------------------------+   |
|                                       |                                       |
|                                       v                                       |
|   +-----------------------------------------------------------------------+   |
|   |                     Reporting & Serialization Layer                   |   |
|   |                 (MarkdownReporter, JSONReporter)                      |   |
|   +-----------------------------------------------------------------------+   |
|                                                                               |
+-------------------------------------------------------------------------------+
```

---

## 2. Core Subsystems

### 2.1 Ingestion & Validation Layer (`driftshield.utils.validation`)
- Validates that inputs conform to 2D tabular formats (`pd.DataFrame`).
- Converts column slices to standardized 1D NumPy arrays (`float64` for numerical, `object` strings for categorical).
- Sanitizes non-finite entries (`NaN`, `+Inf`, `-Inf`) while tracking missing value counts and ratios.
- Aligns discrete categories between reference and inference datasets across the union of observed classes.

### 2.2 Binning & Empirical Distribution Engine (`driftshield.core.binning`)
- Calculates adaptive quantile bin edges $q_0, q_1, \dots, q_k$ on reference data.
- Detects degenerate quantile collapse when low-cardinality discrete integers or dominant modes exist.
- Binds bin ranges with $[-\infty, \dots, +\infty]$ to ensure out-of-range inference samples are correctly classified.

### 2.3 Statistical Metrics Subsystem (`driftshield.metrics`)
- **Numerical Evaluators**:
  - `KSTestEvaluator`: Kolmogorov-Smirnov supremum test with asymptotic series p-values.
  - `PSIEvaluator`: Population Stability Index with continuous $\epsilon$-smoothing.
  - `WassersteinEvaluator`: $L_1$ Earth Mover's Distance with IQR normalization.
  - `MeanStdShiftEvaluator`: Relative centroid drift and variance volatility.
- **Categorical Evaluators**:
  - `ChiSquareEvaluator`: Contingency table homogeneity test.
  - `JensenShannonEvaluator`: Symmetric Kullback-Leibler divergence bounded in $[0, 1]$.
  - `CategoricalPSIEvaluator`: Population stability across categorical buckets.
- **Multivariate Evaluators**:
  - `MMDEvaluator`: Reproducing Kernel Hilbert Space (RKHS) two-sample test using Gaussian RBF kernels with median-heuristic bandwidth and non-parametric permutation significance testing.

### 2.4 Monitoring & Orchestration Subsystem (`driftshield.monitors`, `driftshield.profilers`)
- `TabularDriftProfiler` / `DriftDetector`: Coordinates column-wise and joint evaluations, calculates overall drift ratio, and flags critical violations.
- `ContinuousModelMonitor`: Manages FIFO circular buffers (`collections.deque`) of streaming inference records, evaluating prediction drift and concept drift (accuracy/F1 drop) across rolling temporal windows.

---

## 3. Data Flow Diagram

```
[Reference DataFrame]  [Current DataFrame]
          |                   |
          +---------+---------+
                    |
                    v
          (DataFrame Validation)
                    |
                    v
          (Type Categorization: Numeric vs Categorical)
                    |
        +-----------+-----------+
        |                       |
        v                       v
(Numeric Pipeline)      (Categorical Pipeline)
  - Profile Stats         - Profile Categories
  - Binned Proportions    - Aligned Probabilities
  - KS / PSI / EMD        - Chi-Square / JSD
        |                       |
        +-----------+-----------+
                    |
                    v
          [Optional Multivariate MMD]
                    |
                    v
          (Severity Determination & Thresholding)
                    |
                    v
          [DriftReport Model]
                    |
        +-----------+-----------+
        |                       |
        v                       v
(Markdown Generation)   (JSON Serialization)
```

---

## 4. Architectural Decision Records (ADRs)

### ADR-001: Pydantic v2 as Unified Data Contract
- **Context**: Need strict data validation, serialization, and schema transparency for metric outputs and reports.
- **Decision**: Standardize on Pydantic v2 `BaseModel` schemas (`MetricResult`, `DataProfile`, `DriftReport`).
- **Consequences**: Fast native C-Rust validation, zero manual JSON parser bugs, and clean IDE type hinting.

### ADR-002: Dynamic Quantile Binning with Epsilon Smoothing for PSI
- **Context**: Zero counts in bins produce division-by-zero or $\ln(0)$ errors in Population Stability Index calculations.
- **Decision**: Apply an $\epsilon = 10^{-6}$ smoothing factor to actual and expected proportions:
  $$PSI = \sum (A_i - E_i) \times \ln\left(\frac{A_i + \epsilon}{E_i + \epsilon}\right)$$
  When quantiles collapse due to identical values, fallback smoothly to equal-width bins.
- **Consequences**: Robust calculation across skewed, discrete, or multi-modal distributions without arithmetic runtime errors.

### ADR-003: Permutation Significance Testing for MMD
- **Context**: Asymptotic distributions for kernel MMD depend on infinite spectrum sums which are difficult to calculate analytically.
- **Decision**: Implement a permutation bootstrap test to approximate the null distribution non-parametrically under $H_0: P = Q$.
- **Consequences**: Exact, reliable p-values for multivariate data without restrictive Gaussian assumptions.

### ADR-004: Pure Python Vectorization over Heavy C-Extensions
- **Context**: Library must install and execute instantaneously on any OS and Python 3.10-3.13 without compiler requirements.
- **Decision**: Build exclusively upon NumPy and SciPy vectorization rather than Cython or custom C++ extensions.
- **Consequences**: Zero compilation friction, maximum portability, and sub-millisecond execution for standard batch sizes.

---

## 5. Security & Sandbox Boundary
- All inputs are strictly processed in-memory without invoking system subshells or arbitrary code execution.
- File serialization via `JSONReporter.save()` accepts explicit destination paths and ensures parent directories are created safely.
- No network communication or third-party tracking calls are made.

---

## 6. Failure Modes & Fault Isolation

| Potential Fault | Mitigation / Architectural Defense | Resulting Behavior |
|:---|:---|:---|
| Empty reference or current dataset | `validate_dataframe()` checks row counts $\ge 1$ | Raises descriptive `DataValidationError` |
| Feature missing from inference batch | Target feature schema comparison | Raises `DataValidationError` detailing missing columns |
| Constant column with zero variance | Explicit degenerate handling in `KSTestEvaluator`, `PSIEvaluator`, and `WassersteinEvaluator` | Yields $0.0$ distance if both constant and equal; $1.0$ if unequal |
| Infinite or NaN values in numerical columns | `clean_numeric_array()` filters non-finite values | Profiles valid entries; logs missing value ratio |
| Novel unseen categorical label | `align_categorical_distributions()` computes union of labels | Categorical tests evaluate probability shift safely |
