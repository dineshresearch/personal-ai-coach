# Thin aliases over the CLI, so a reviewer can run the whole project with one word.
# The commands are the documented ones: `make demo` is exactly the README quick start.
# Nothing here is required — every target is a plain `python -m coach.cli ...` call.

PY      ?= python
OUT     ?= out
END     ?= 2026-03-01
WEEK    ?= 2026-02-23
SEED    ?= 7
PERSONA ?= master-endurance-38
ARMS    ?= full,no_retrieval,rules_only
POLIES  ?= exact,sloppy,overreach,undertrain

.PHONY: help install test ingest plan eval sim sweep report demo gif docker clean

help:
	@echo "install  pip install -e .[dev] and build the retrieval index"
	@echo "test     the whole pytest suite (~55 s, single core)"
	@echo "ingest   synthetic athlete -> $(OUT)/coach.db"
	@echo "plan     coach one day end to end"
	@echo "eval     scenario suite across $(ARMS), with the judge and kappa against the labels"
	@echo "sim      a 12-week season, one arm and policy"
	@echo "sweep    arms x policies x seeds -> docs/tuning-log.md"
	@echo "report   week HTML (out/weeks) and the eval index (out/reports)"
	@echo "demo     the definition of done: ingest, 14 planned days, eval, week report"
	@echo "gif      demo frames -> out/coach-demo.gif (needs ffmpeg and Chrome/Edge)"
	@echo "docker   build the image"

install:
	$(PY) -m pip install -e ".[dev]"
	$(PY) -m coach.cli index

test:
	$(PY) -m pytest

ingest:
	$(PY) -m coach.cli ingest --synthetic --persona $(PERSONA) --weeks 12 --seed $(SEED) --end $(END) --index

plan:
	$(PY) -m coach.cli plan --day $(END) --arm full --persona $(PERSONA) --seed $(SEED) --provider sim

eval:
	$(PY) -m coach.cli eval --end $(END) --seed $(SEED) --provider sim --judge \
	  --calibrate data/judge/labels.yaml,data/judge/labels_holdout.yaml --failures

sim:
	$(PY) -m coach.cli sim --weeks 12 --arms full --policies exact --seed $(SEED) --start $(END) --provider sim

sweep:
	$(PY) scripts/sweep.py --weeks 12 --arms $(ARMS) --policies $(POLIES) --seeds $(SEED)

report:
	$(PY) -m coach.cli report --week $(WEEK) --arm full --provider sim
	$(PY) -m coach.cli report

demo:
	$(PY) -m coach.cli ingest --synthetic --persona $(PERSONA) --weeks 12 --seed $(SEED) --end $(END) --index
	$(PY) -m coach.cli demo --day $(END) --days 14 --seed $(SEED) --provider sim
	$(PY) -m coach.cli eval --end $(END) --seed $(SEED) --provider sim --judge \
	  --calibrate data/judge/labels.yaml,data/judge/labels_holdout.yaml
	$(PY) -m coach.cli report --week $(WEEK) --arm full --provider sim
	@echo "open $(OUT)/weeks/$(WEEK).html and $(OUT)/reports/index.html"

# The frames and the GIF are a by-product of the same run: demo writes PNG slides when
# FRAMES points at a directory, then encodes out/coach-demo.gif if ffmpeg is on PATH.
gif:
	$(PY) -m coach.cli demo --day $(END) --seed $(SEED) --provider sim --frames $(OUT)/frames

docker:
	docker build -t coach .

clean:
	rm -rf $(OUT)/reports $(OUT)/weeks $(OUT)/traces $(OUT)/frames $(OUT)/demo $(OUT)/coach.db
