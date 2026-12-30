# Daily portfolio run log

Dates use America/Los_Angeles. Results are prototype measurements, not production or customer outcomes.

## 2026-12-30: Bakery demand planning

- Selected the highest-ranked eligible ready idea, forecasting bakery quantities. No project was marked In progress; the previous published project was classification, so this is a different type.
- Built a local prototype using generated synthetic demand for six items. The 510-item-day holdout covers days 280-364, after the fixed training cutoff at day 279. At a 3:1 shortage-to-leftover cost, the model's total weighted cost was 5,705 versus 6,800 for a recent-same-weekday baseline (16.1% lower).
- Kept a visible miss: on day 341, simulated cinnamon-roll demand was 62; the model ordered 45 and incurred 51 weighted cost versus the baseline's 24. Raw decisions and metrics are in the [project results](projects/2026-12-30-bakery-demand-planning/results/).
- Fresh Python 3.12 environments installed the pinned dependencies; all five project tests and the repository's 115 tests passed, and `main.py` regenerated the reported metrics. Ruff checks passed and Gitleaks found no leaks in the source tree. No external, employer, client, or personal data was used.
- Verified publication of [e37b7c2](https://github.com/Manzoor25/ml-mastery-lab/commit/e37b7c24f3362b4f729037453f76f44188b83046): the [portfolio tests](https://github.com/Manzoor25/ml-mastery-lab/actions/runs/52857978138) and [repository CI](https://github.com/Manzoor25/ml-mastery-lab/actions/runs/52857978115) passed. GitHub Pages built that revision, and the [home page](https://manzoor25.github.io/ml-mastery-lab/) and [project story](https://manzoor25.github.io/ml-mastery-lab/2026-12-30-bakery-demand-planning.html) returned HTTP 200 with the expected content.

## 2026-12-29: Library transfer triage

- Selected the first [backlog](BACKLOG.md) idea, classification and ranking under a fixed courier budget. Used this existing repository and left its learning curriculum unchanged.
- Built the [prototype](projects/2026-12-29-library-transfer-triage/) with synthetic data and no paid services. The model flagged 129 late transfers; the least-slack rule flagged 124. Both flagged 150 of 900 held-out cases. The model missed 138 late transfers.
- Ran the documented commands with a fresh Python 3.12 virtual environment and passed five focused tests. See the [raw metrics](projects/2026-12-29-library-transfer-triage/results/metrics.json) and [holdout decisions](projects/2026-12-29-library-transfer-triage/results/holdout.csv).
- Checked the new links and reconciled published metrics with the raw decisions. The staged Gitleaks scan found no secrets.
- Verified publication of [164fdae](https://github.com/Manzoor25/ml-mastery-lab/commit/164fdaeda6cbdc6de100d247a8608d6bb4c87173): the [portfolio tests](https://github.com/Manzoor25/ml-mastery-lab/actions/runs/52699574392) and [existing CI](https://github.com/Manzoor25/ml-mastery-lab/actions/runs/52699574435) passed. GitHub Pages built that revision, and the [home page](https://manzoor25.github.io/ml-mastery-lab/) and [project story](https://manzoor25.github.io/ml-mastery-lab/2026-12-29-library-transfer-triage.html) returned HTTP 200 with the expected content.
