.PHONY: help replicate_all replicate_smoke list

help:
	@echo "make replicate_all     rerun every experiment (GPU, ~88 L4 GPU-hours; rerun to resume)"
	@echo "make replicate_smoke   toy-sized run of every stage (CPU, ~10 min)"
	@echo "make list              list stages with GPU-hour estimates"

replicate_all:
	./replicate.sh

replicate_smoke:
	rm -rf runs/smoke
	./replicate.sh --smoke

list:
	./replicate.sh --list
