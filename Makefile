.PHONY: install test test-fast leaderboard leaderboard-json metric-divergence leak-attribution match-significance synth rl-smoke rl-train selfplay-smoke selfplay-train selfplay-tabular selfplay-tabular-smoke demo demo-build clean

# Editable install with all extras (OpenSpiel, model SDKs, RL stack, demo).
# The `all` extra pulls in everything the offline test suite and smoke loops
# need — no API keys or Tinker account required to run them.
install:
	python -m pip install -e ".[all]"

# Full test suite (OpenSpiel-marked tests run only if pyspiel is installed).
test:
	python -m pytest -q

# Pure-Python tests only (skip anything needing OpenSpiel).
test-fast:
	python -m pytest -q -m "not openspiel"

# Reproduce the credential-free leaderboard for every variant.
# Override MODEL/PROVIDER to run a real frontier model, e.g.:
#   make leaderboard PROVIDER=anthropic MODEL=claude-opus-4-8
PROVIDER ?= fake
MODEL ?=
ITERATIONS ?= 2000
MODEL_FLAG := $(if $(MODEL),--model $(MODEL),)

leaderboard:
	@for v in kuhn leduc holdem; do \
		echo "## $$v"; \
		python -m pokereval.cli run --variant $$v --iterations $(ITERATIONS) \
			--provider $(PROVIDER) $(MODEL_FLAG); \
		echo ""; \
	done

# Emit machine-readable JSON for a single variant (default leduc) for archival.
VARIANT ?= leduc
leaderboard-json:
	python -m pokereval.cli run --variant $(VARIANT) --iterations $(ITERATIONS) \
		--provider $(PROVIDER) $(MODEL_FLAG) --format json

# Action-match vs. exploitability: a credential-free policy panel showing the two
# metrics disagree (and move together the wrong way). No model, no API keys.
metric-divergence:
	python -m pokereval.cli metric-divergence --variant $(VARIANT) --iterations $(ITERATIONS)

# Exploitability leak attribution: localize *which* decisions a policy bleeds
# chips on. Defaults to the collapsed (Nash-argmax) policy — the Phase-2 mode
# collapse — and ranks the leaking nodes. No model, no API keys.
POLICY ?= collapsed
leak-attribution:
	python -m pokereval.cli leak-attribution --variant $(VARIANT) \
		--iterations $(ITERATIONS) --policy $(POLICY)

# How many hands to *trust* a head-to-head result — the statistical-power
# companion to exploitability, plus the duplicate (seat-swap) variance-reduction
# saving. Credential-free (CFR policies vs each other). Defaults to Nash vs the
# collapsed Phase-2 policy; try POLICY_A=nash POLICY_B=uniform for the
# high-variance regime where sample size (and duplicate scoring) really matters.
POLICY_A ?= nash
POLICY_B ?= collapsed
DEALS ?= 3000
match-significance:
	python -m pokereval.cli match-significance --variant $(VARIANT) \
		--iterations $(ITERATIONS) --policy-a $(POLICY_A) --policy-b $(POLICY_B) \
		--deals $(DEALS)

# Generate CFR/Nash-labeled synthetic spots (Phase 2 flywheel).
# e.g. make synth VARIANT=leduc TAG=mixed OUT=data/leduc_mixed.jsonl
TAG ?=
OUT ?= data/$(VARIANT)_synth.jsonl
TAG_FLAG := $(if $(TAG),--tag $(TAG),)
synth:
	python -m pokereval.cli synth --variant $(VARIANT) --iterations $(ITERATIONS) \
		--out $(OUT) $(TAG_FLAG)

# RLVR (Phase 2). rl-smoke runs the loop fully offline (mock backend, no account).
# rl-train runs the live Tinker training run (needs Tinker billing + W&B).
rl-smoke:
	python -m pokereval.cli rl-train --variant leduc --preset smoke

rl-train:
	python -m pokereval.cli rl-train --variant leduc --preset real --live --wandb

# Phase 3 self-play. selfplay-smoke runs fully offline (mock backend, no account).
selfplay-smoke:
	python -m pokereval.cli rl-selfplay --variant leduc --preset smoke

selfplay-train:
	python -m pokereval.cli rl-selfplay --variant leduc --preset real --live --wandb

# Credential-free TABULAR self-play — the loop made to actually learn offline.
# The headline run (~30s) drives Leduc exploitability from the uniform ~2.37 down
# toward ~1.6, below the collapsed RLVR policy's 1.75. No API keys, no Tinker.
selfplay-tabular:
	python -m pokereval.cli rl-selfplay --variant leduc --preset real --tabular --iterations 1000

# Fast mechanics check of the tabular loop (a handful of steps).
selfplay-tabular-smoke:
	python -m pokereval.cli rl-selfplay --variant leduc --preset smoke --tabular --iterations 200

# Phase 3 demo: serve the Phase-2 finding as a local web app (offline, no keys).
# First run computes the CFR analysis and caches it; subsequent runs are instant.
demo:
	python -m pokereval.cli demo --port 8000

# Force-recompute the cached solver analysis (e.g. after solver changes).
demo-build:
	python -m pokereval.cli demo --rebuild --port 8000

clean:
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	rm -rf .pytest_cache
