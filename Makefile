.PHONY: check demo bench scale-bench verify-scale
check:
	python3 -m unittest discover -s tests -v
	python3 -m compileall -q arl benchmarks verify_scale.py

demo:
	python3 -m arl.cli

bench:
	python3 -m benchmarks.run

scale-bench:
	python3 -m benchmarks.scale_bench

verify-scale:
	python3 verify_scale.py
