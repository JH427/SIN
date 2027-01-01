.DEFAULT_GOAL := all
-include local.mk
BLOOD ?= $(or $(realpath tools/blood),blood)
FTLC ?= $(or $(realpath tools/ftlc),ftlc)
export BLOOD FTLC
CFLAGS := -std=c23 -O3 -march=znver5 -Wall -Wextra -Werror -ffp-contract=off -fPIC -Iinclude
LIB := runtime/lib/libsin.so
OBJ := build/dispatch.o build/gcc.o build/clang.o build/gpu.o build/resident.o build/qwen.o build/gguf.o build/plan.o build/decode.o
.PHONY: all test clean run gpu
all: build/sin build/worker build/warforge build/sin-sh runtime/lib/libwarforge.so
gpu: $(LIB)
.PHONY: forge
forge: gpu pipeline pipeline27 pipeline27-twin four
build/warforge build/sin-sh: build/sin
	ln -sfn sin $@
runtime/lib/libwarforge.so: $(LIB)
	cp -f $(LIB) $@
build runtime/lib:
	mkdir -p $@
$(OBJ): src/engine.h include/sin.h src/internal.h | build
build/gcc.o build/clang.o: src/block.h
build/gcc.o: src/gcc.c
	gcc $(CFLAGS) -c src/gcc.c -o $@
build/clang.o: src/clang.c
	clang $(CFLAGS) -c src/clang.c -o $@
build/dispatch.o: src/dispatch.c
	clang $(CFLAGS) -c src/dispatch.c -o $@
build/gpu.o: src/gpu.hip
	hipcc -O3 -fPIC --offload-arch=gfx1151 -Iinclude -c src/gpu.hip -o $@
build/worker: src/worker.c src/engine.h | build
	$(FTLC) -std=c23 -O3 -Isrc src/worker.c -o $@
build/%.o: src/%.c
	clang $(CFLAGS) -c $< -o $@
build/%.o: src/%.hip
	hipcc -O3 -fPIC --offload-arch=gfx1151 -Iinclude -c $< -o $@
$(LIB): $(OBJ) src/exports.map | runtime/lib
	hipcc --offload-arch=gfx1151 -shared $(OBJ) -lm -Wl,-z,defs,--version-script=src/exports.map,-soname,libsin.so -o $@
build/sin: runtime/*.blood $(LIB)
	cd runtime && $(BLOOD) build --release -o ../$@
run: all
	./sin
clean:
	rm -rf build $(LIB) runtime/lib/libwarforge.so
build/contract: tests/contract.c $(LIB) include/sin.h
	clang $(CFLAGS) tests/contract.c -Lruntime/lib -lsin -o $@
test: export LD_LIBRARY_PATH := $(CURDIR)/runtime/lib$(if $(LD_LIBRARY_PATH),:$(LD_LIBRARY_PATH))
test: all build/contract build/mapped
	cd runtime && $(BLOOD) check && $(BLOOD) test --engine native && $(BLOOD) lint
	./build/contract
	./build/mapped
	./sin
build/mapped: tests/mapped.c $(LIB) include/sin.h
	clang $(CFLAGS) tests/mapped.c -Lruntime/lib -lsin -o $@
MODEL ?= models/stories260K.gguf
REFERENCE ?= tools/llama-completion
.PHONY: integration compare demo
integration: all
	python3 tests/generate.py "$(MODEL)"
compare: all
	python3 tests/generate.py "$(MODEL)" "$(REFERENCE)"
demo: all
	./sin generate "$(MODEL)" 'Once upon a time' 32 auto

QWEN ?= models/Qwen3-0.6B-Q4_0.gguf
.PHONY: qwen-test qwen-demo qwen-bench
qwen-test: all
	PYTHONPATH=$(CURDIR) .venv/bin/python -P tests/qwen_smoke.py "$(QWEN)"
qwen-demo: all
	./sin qwen "$(QWEN)" 'The capital of France is' -n 16
qwen-bench: all
	mkdir -p build
	.venv/bin/python -m qwen.bench "$(QWEN)" "$(dir $(REFERENCE))" --out build/qwen-benchmark.json
build/qwen.o: src/packed.hpp src/dequant.hpp src/batch.hpp src/selection.hpp src/online.hpp src/paired.hpp src/grouped.hpp src/jobs.hpp src/v6wmma.hpp

# Opt-in checks. Keep recorded measurements immutable; use build/ for reruns.
.PHONY: phase3-test
DENSE ?= models/Qwen3-8B-Q4_1.gguf
CODER ?= models/Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf
phase3-test: qwen-test
	test -f "$(DENSE)" && test -f "$(CODER)"
	PYTHONPATH=$(CURDIR) .venv/bin/python -P tests/qwen_boundary.py "$(QWEN)"
	.venv/bin/python -m qwen.phase3_check "$(QWEN)" "$(DENSE)" "$(CODER)" >build/phase3-check.jsonl
	.venv/bin/python -m qwen.packed_probe "$(DENSE)" "$(CODER)" "$(QWEN)" >build/phase3-probe.jsonl

.PHONY: phase4-scheduler phase4-test phase4-lab
phase4-scheduler:
	./scheduler/build.sh
	PYTHONPATH=$(CURDIR) .venv/bin/python -BP tests/lookup_cpu.py
phase4-test: all phase4-scheduler
	PYTHONPATH=$(CURDIR) SIN_Q_MODE=fast .venv/bin/python -BP tests/ascend.py "$(QWEN)"
	SIN_Q_MODE=fast .venv/bin/python -m qwen.phase3_check "$(QWEN)" "$(DENSE)" "$(CODER)" >build/check4.jsonl
phase4-lab: | build
	mkdir -p build/bandwidth build/compiler build/format
	hipcc -O3 -march=native --offload-arch=gfx1151 -pthread src/bandwidth.hip -o build/bandwidth/test
	hipcc -O3 -march=native --offload-arch=gfx1151 src/wmma.hip -lhiprtc -o build/compiler/wmma
	hipcc -O3 --offload-arch=gfx1151 -fPIC -shared src/shnf.hip -o build/format/shnf.so
	build/bandwidth/test >build/bandwidth/bandwidth.csv
	.venv/bin/python -m qwen.wmma "$(DENSE)" >build/compiler/wmma.json
	.venv/bin/python -m qwen.shnf "$(CODER)" --gpu >build/format/shnf-gpu.json

.PHONY: check-cpu check-hybrid race
check-cpu:
	python3 -B -m unittest forge.test_format forge.test_cli
	python3 -B -m unittest discover -s tests -p 'test*api.py'
	python3 -m unittest discover -s tests -p 'test_policy.py'
	python3 -B -m hybrid.test_inspect
	python3 -B -m hybrid.test_dense27
	python3 -B -m unittest hybrid.test_qwen4 hybrid.test_ple4 experimental.warp.test_warp
	python3 -B -m unittest experimental.warp.stack.test_stack
	python3 -B -m unittest experimental.warp.cascade.test_reduce experimental.warp.evolve.test_search
	python3 -B -m experimental.warp.cascade.report
	python3 -B -m experimental.warp.cascade.wide_report
	python3 -B -m experimental.warp.cascade.source_report
	python3 -B -m experimental.warp.evolve.report
	python3 -B -m unittest experimental.warp.stack.test_gpu experimental.warp.qualify.test_report experimental.warp.kernel.test_report
	python3 -B -m unittest experimental.warp.velocity.test_velocity experimental.warp.spec3.test_spec3 experimental.warp.ruler.test_ruler
	python3 -B -m unittest experimental.warp.structure.test_structure experimental.warp.vector2.test_counters
	python3 -B -m unittest experimental.warp.mutation.test_mutation
	python3 -B -m experimental.warp.fusion.profile
	python3 -B -m experimental.warp.kernel.report
	python3 -B -m experimental.warp.qualify.report
	python3 -B -m experimental.warp.qualify.surge_report
	python3 -B -m experimental.warp.format2.study
	python3 -B -m experimental.context_suite --self-test
	python3 -B -m hybrid.test_delta
check-hybrid:
	python3 -B -m hybrid.test_delta --hip
race: gpu phase4-scheduler
	.venv/bin/python -m experimental.race "$(DENSE)" "$(CODER)" --draft "$(QWEN)" --source experimental/table.inc

# Phase VI research targets. No compiler downloads or implicit model search.
.PHONY: hybrid-cpu hybrid-hip hybrid-test hybrid-compare phase6-test
build/hybrid/decoder.so: hybrid/backbone.cpp hybrid/transition.cpp
	mkdir -p build/hybrid
	g++ -O3 -fopenmp -march=znver5 -std=c++17 -fPIC -shared $^ -o $@
build/hybrid/device.so: hybrid/delta.hip hybrid/project.hip
	mkdir -p build/hybrid
	hipcc -O3 --offload-arch=gfx1151 -fPIC -shared $^ -o $@
hybrid-cpu: build/hybrid/decoder.so
hybrid-hip: hybrid-cpu build/hybrid/device.so
build/v6journal/test: hybrid/test_journal.cpp hybrid/journal.hpp hybrid/mtp.hpp
	mkdir -p build/v6journal
	g++ -std=c++17 -O3 -ffp-contract=off -Wall -Wextra -Werror $< -o $@
build/v6hybrid/backbone.so: hybrid/backbone.cpp
	mkdir -p build/v6hybrid
	g++ -std=c++17 -O3 -fPIC -shared $< -o $@
hybrid-test: build/v6hybrid/backbone.so build/v6journal/test build/ghost/test build/ghost/test-pool
	python3 -B -m hybrid.test_backbone
	build/v6journal/test
	build/ghost/test
	build/ghost/test-pool
hybrid-compare: hybrid-hip
	.venv/bin/python -B -m hybrid.test_transition
	test -f "$(HYBRID)"
	.venv/bin/python -m hybrid.compare "$(HYBRID)" --hip --mtp
	.venv/bin/python -m hybrid.verify "$(HYBRID)" --hip
build/v6dense/v6wmma: src/v6wmma.hip src/v6wmma.hpp src/qwen.hip src/batch.hpp src/selection.hpp src/online.hpp src/packed.hpp src/dequant.hpp src/grouped.hpp src/jobs.hpp src/paired.hpp
	mkdir -p build/v6dense
	hipcc -std=c++20 -O3 -march=native --offload-arch=gfx1151 $< -o $@
phase6-test: gpu hybrid-test
	.venv/bin/python -m experimental.grouped "$(CODER)"
	.venv/bin/python -m experimental.dense_calls "$(DENSE)"

.PHONY: pipeline pipeline-test kv-probe
build/hybrid/pipeline.so: hybrid/pipeline.hip hybrid/recall.hpp hybrid/routes.hpp src/jobs.hpp hybrid/project.hip src/selection.hpp src/dequant.hpp
	mkdir -p build/hybrid
	hipcc -std=c++20 -O3 --offload-arch=gfx1151 -shared -fPIC $< -o $@
pipeline: hybrid-hip build/hybrid/pipeline.so
pipeline-test: pipeline
	.venv/bin/python -B -m unittest hybrid.test_prompt_tiles hybrid.test_recall
	test -f "$(HYBRID)"
	.venv/bin/python -B -m hybrid.pipeline "$(HYBRID)"
build/vicache/kv.so: experimental/kv.cpp
	mkdir -p build/vicache
	g++ -std=c++17 -O3 -shared -fPIC $< -o $@
kv-probe: gpu build/vicache/kv.so
	.venv/bin/python -B -m experimental.kv --self-test
	.venv/bin/python -B -m experimental.kv "$(DENSE)" --positions 512

.PHONY: pipeline27
pipeline27: hybrid-hip build/hybrid/pipeline27.so
build/hybrid/pipeline27.so: hybrid/pipeline.hip hybrid/recall.hpp hybrid/project.hip src/selection.hpp src/dequant.hpp src/jobs.hpp
	mkdir -p build/hybrid
	hipcc -std=c++20 -O3 -DSIN_DENSE27 --offload-arch=gfx1151 -shared -fPIC $< -o $@

.PHONY: pipeline-long pipeline27-long
pipeline-long: hybrid-hip build/hybrid/pipeline-long.so
pipeline27-long: hybrid-hip build/hybrid/pipeline27-long.so
build/hybrid/pipeline27-long.so: LONG_FLAGS=-DSIN_DENSE27
build/hybrid/pipeline-long.so build/hybrid/pipeline27-long.so: hybrid/pipeline.hip hybrid/recall.hpp hybrid/routes.hpp hybrid/project.hip src/jobs.hpp src/selection.hpp src/dequant.hpp
	mkdir -p build/hybrid
	hipcc -std=c++20 -O3 -DSIN_LONG $(LONG_FLAGS) --offload-arch=gfx1151 -shared -fPIC $< -o $@

.PHONY: four
four: hybrid-hip build/hybrid/four.so
build/hybrid/four.so: hybrid/four.hip hybrid/iq4.hpp hybrid/hc4.hpp hybrid/pipeline.hip hybrid/recall.hpp hybrid/routes.hpp hybrid/project.hip src/jobs.hpp src/selection.hpp src/dequant.hpp
	mkdir -p build/hybrid
	hipcc -std=c++20 -O3 --offload-arch=gfx1151 -shared -fPIC $< -o $@

.PHONY: pipeline27-twin
pipeline27-twin: hybrid-hip build/hybrid/pipeline27-twin.so
build/hybrid/pipeline27-twin.so: hybrid/pipeline.hip hybrid/recall.hpp hybrid/twin27.hpp hybrid/project.hip src/selection.hpp src/dequant.hpp src/jobs.hpp
	mkdir -p build/hybrid
	hipcc -std=c++20 -O3 -DSIN_DENSE27 -DSIN_TWIN27 --offload-arch=gfx1151 -shared -fPIC $< -o $@

.PHONY: four-long
four-long: hybrid-hip build/hybrid/four-long.so
build/hybrid/four-long.so: hybrid/four.hip hybrid/iq4.hpp hybrid/hc4.hpp hybrid/pipeline.hip hybrid/recall.hpp hybrid/routes.hpp hybrid/project.hip src/jobs.hpp src/selection.hpp src/dequant.hpp hybrid/qsa.hpp
	mkdir -p build/hybrid
	hipcc -std=c++20 -O3 -DSIN_LONG -DSIN_QSA -DSIN_WAVE32 --offload-arch=gfx1151 -shared -fPIC $< -o $@

.PHONY: wave32
wave32: build/format/wave.so hybrid-hip build/hybrid/four-wave.so build/hybrid/pipeline-wave.so
build/format/wave.so: forge/wave.cpp
	mkdir -p build/format
	g++ -std=c++17 -O3 -fPIC -Wall -Wextra -Werror -shared $< -o $@

build/hybrid/pipeline-wave.so: hybrid/pipeline.hip hybrid/recall.hpp hybrid/routes.hpp src/jobs.hpp hybrid/project.hip src/selection.hpp src/dequant.hpp
	mkdir -p build/hybrid
	hipcc -std=c++20 -O3 -DSIN_WAVE32 --offload-arch=gfx1151 -shared -fPIC $< -o $@

build/hybrid/four-wave.so: hybrid/four.hip hybrid/iq4.hpp hybrid/hc4.hpp hybrid/pipeline.hip hybrid/recall.hpp hybrid/routes.hpp hybrid/project.hip src/jobs.hpp src/selection.hpp src/dequant.hpp
	mkdir -p build/hybrid
	hipcc -std=c++20 -O3 -DSIN_WAVE32 --offload-arch=gfx1151 -shared -fPIC $< -o $@

.PHONY: wave32-test
wave32-test: build/format/wave.so
	python3 -B -m unittest forge.test_wave experimental.forge.quant
	python3 -B -m experimental.forge.index

.PHONY: shadow-head
shadow-head: build/hybrid/shadow.so
build/hybrid/shadow.so: experimental/forge/shadow.hip hybrid/pipeline.hip hybrid/project.hip hybrid/recall.hpp hybrid/routes.hpp src/dequant.hpp src/selection.hpp src/jobs.hpp
	mkdir -p build/hybrid
	hipcc -std=c++20 -O3 --offload-arch=gfx1151 -shared -fPIC $< -o $@

# Optional measurement libraries; never selected by normal inference.
.PHONY: draft6 qsa-prefetch route-pair
draft6: hybrid-hip build/hybrid/pipeline-6.so build/hybrid/four-6.so
qsa-prefetch: hybrid-hip build/hybrid/four-prefetch.so
route-pair: hybrid-hip build/hybrid/pipeline-route.so build/hybrid/four-route.so
build/hybrid/pipeline-6.so: hybrid/pipeline.hip hybrid/recall.hpp hybrid/routes.hpp src/jobs.hpp hybrid/project.hip src/selection.hpp src/dequant.hpp experimental/forge/draft6.hpp
	mkdir -p build/hybrid
	hipcc -std=c++20 -O3 -DSIN_DRAFT6 --offload-arch=gfx1151 -shared -fPIC $< -o $@
build/hybrid/four-6.so: hybrid/four.hip hybrid/iq4.hpp hybrid/hc4.hpp hybrid/pipeline.hip hybrid/recall.hpp hybrid/routes.hpp hybrid/project.hip src/jobs.hpp src/selection.hpp src/dequant.hpp experimental/forge/draft6.hpp
	mkdir -p build/hybrid
	hipcc -std=c++20 -O3 -DSIN_DRAFT6 --offload-arch=gfx1151 -shared -fPIC $< -o $@
build/hybrid/four-prefetch.so: hybrid/four.hip hybrid/iq4.hpp hybrid/hc4.hpp hybrid/pipeline.hip hybrid/recall.hpp hybrid/routes.hpp hybrid/project.hip src/jobs.hpp src/selection.hpp src/dequant.hpp hybrid/qsa.hpp
	mkdir -p build/hybrid
	hipcc -std=c++20 -O3 -DSIN_LONG -DSIN_QSA -DSIN_WAVE32 -DSIN_PREFETCH --offload-arch=gfx1151 -shared -fPIC $< -o $@
build/hybrid/pipeline-route.so: hybrid/pipeline.hip hybrid/recall.hpp hybrid/routes.hpp src/jobs.hpp hybrid/project.hip src/selection.hpp src/dequant.hpp
	mkdir -p build/hybrid
	hipcc -std=c++20 -O3 -DSIN_ROUTE_PAIR --offload-arch=gfx1151 -shared -fPIC $< -o $@
build/hybrid/four-route.so: hybrid/four.hip hybrid/iq4.hpp hybrid/hc4.hpp hybrid/pipeline.hip hybrid/recall.hpp hybrid/routes.hpp hybrid/project.hip src/jobs.hpp src/selection.hpp src/dequant.hpp
	mkdir -p build/hybrid
	hipcc -std=c++20 -O3 -DSIN_ROUTE_PAIR --offload-arch=gfx1151 -shared -fPIC $< -o $@

# Prompt-only batching. No changes to the installed short kernels or profiles.
.PHONY: bulk bulk-matrix
bulk: hybrid-hip build/hybrid/pipeline-bulk.so build/hybrid/pipeline27-bulk.so build/hybrid/four-bulk.so
bulk-matrix: bulk build/hybrid/pipeline-matrix.so build/hybrid/pipeline27-matrix.so build/hybrid/four-matrix.so
build/hybrid/pipeline-bulk.so: hybrid/pipeline.hip hybrid/recall.hpp hybrid/routes.hpp src/jobs.hpp hybrid/project.hip src/selection.hpp src/dequant.hpp
	mkdir -p build/hybrid
	hipcc -std=c++20 -O3 -DSIN_BULK --offload-arch=gfx1151 -shared -fPIC $< -o $@
build/hybrid/pipeline-matrix.so: hybrid/pipeline.hip hybrid/recall.hpp hybrid/routes.hpp src/jobs.hpp hybrid/project.hip src/selection.hpp src/dequant.hpp hybrid/bulk_matrix.hpp
	mkdir -p build/hybrid
	hipcc -std=c++20 -O3 -DSIN_BULK -DSIN_MATRIX64 --offload-arch=gfx1151 -shared -fPIC $< -o $@
build/hybrid/four-bulk.so: hybrid/four.hip hybrid/iq4.hpp hybrid/hc4.hpp hybrid/pipeline.hip hybrid/recall.hpp hybrid/routes.hpp hybrid/project.hip src/jobs.hpp src/selection.hpp src/dequant.hpp hybrid/qsa.hpp
	mkdir -p build/hybrid
	hipcc -std=c++20 -O3 -DSIN_BULK -DSIN_LONG -DSIN_QSA --offload-arch=gfx1151 -shared -fPIC $< -o $@
build/hybrid/four-matrix.so: hybrid/four.hip hybrid/iq4.hpp hybrid/hc4.hpp hybrid/pipeline.hip hybrid/recall.hpp hybrid/routes.hpp hybrid/project.hip src/jobs.hpp src/selection.hpp src/dequant.hpp hybrid/qsa.hpp hybrid/bulk_matrix.hpp
	mkdir -p build/hybrid
	hipcc -std=c++20 -O3 -DSIN_BULK -DSIN_LONG -DSIN_QSA -DSIN_MATRIX64 --offload-arch=gfx1151 -shared -fPIC $< -o $@
build/hybrid/pipeline27-bulk.so: hybrid/pipeline.hip hybrid/recall.hpp hybrid/twin27.hpp hybrid/project.hip src/selection.hpp src/dequant.hpp src/jobs.hpp
	mkdir -p build/hybrid
	hipcc -std=c++20 -O3 -DSIN_BULK -DSIN_DENSE27 -DSIN_TWIN27 --offload-arch=gfx1151 -shared -fPIC $< -o $@
build/hybrid/pipeline27-matrix.so: hybrid/pipeline.hip hybrid/recall.hpp hybrid/twin27.hpp hybrid/project.hip src/selection.hpp src/dequant.hpp src/jobs.hpp hybrid/bulk_matrix.hpp
	mkdir -p build/hybrid
	hipcc -std=c++20 -O3 -DSIN_BULK -DSIN_DENSE27 -DSIN_TWIN27 -DSIN_MATRIX64 --offload-arch=gfx1151 -shared -fPIC $< -o $@

.PHONY: bulk-correct
bulk-correct: bulk build/hybrid/pipeline-correct.so build/hybrid/pipeline27-correct.so build/hybrid/four-correct.so
build/hybrid/pipeline-correct.so: hybrid/pipeline.hip hybrid/recall.hpp hybrid/routes.hpp src/jobs.hpp hybrid/project.hip src/selection.hpp src/dequant.hpp hybrid/bulk_matrix.hpp
	mkdir -p build/hybrid
	hipcc -std=c++20 -O3 -DSIN_BULK -DSIN_MATRIX64 -DSIN_CORRECT --offload-arch=gfx1151 -shared -fPIC $< -o $@
build/hybrid/pipeline27-correct.so: hybrid/pipeline.hip hybrid/recall.hpp hybrid/twin27.hpp hybrid/project.hip src/selection.hpp src/dequant.hpp src/jobs.hpp hybrid/bulk_matrix.hpp
	mkdir -p build/hybrid
	hipcc -std=c++20 -O3 -DSIN_BULK -DSIN_DENSE27 -DSIN_TWIN27 -DSIN_MATRIX64 -DSIN_CORRECT --offload-arch=gfx1151 -shared -fPIC $< -o $@
build/hybrid/four-correct.so: hybrid/four.hip hybrid/iq4.hpp hybrid/hc4.hpp hybrid/pipeline.hip hybrid/recall.hpp hybrid/routes.hpp hybrid/project.hip src/jobs.hpp src/selection.hpp src/dequant.hpp hybrid/qsa.hpp hybrid/bulk_matrix.hpp
	mkdir -p build/hybrid
	hipcc -std=c++20 -O3 -DSIN_BULK -DSIN_LONG -DSIN_QSA -DSIN_MATRIX64 -DSIN_CORRECT --offload-arch=gfx1151 -shared -fPIC $< -o $@

.PHONY: distribution
distribution: build/format/distribution.so
build/format/distribution.so: experimental/forge/distribution.cpp
	mkdir -p build/format
	g++ -std=c++17 -O3 -fPIC -Wall -Wextra -Werror -shared $< -o $@

# MoE-only larger prompt workspaces; expert WMMA is measurement-only.
.PHONY: span span-expert
span: hybrid-hip build/hybrid/pipeline-span.so build/hybrid/four-span.so
span-expert: span build/hybrid/pipeline-expert.so build/hybrid/four-expert.so
build/hybrid/pipeline-span.so: hybrid/pipeline.hip hybrid/recall.hpp hybrid/routes.hpp src/jobs.hpp hybrid/project.hip src/selection.hpp src/dequant.hpp hybrid/bulk_matrix.hpp
	mkdir -p build/hybrid
	hipcc -std=c++20 -O3 -DSIN_BULK -DSIN_SPAN --offload-arch=gfx1151 -shared -fPIC $< -o $@
build/hybrid/pipeline-expert.so: hybrid/pipeline.hip hybrid/recall.hpp hybrid/routes.hpp src/jobs.hpp hybrid/project.hip src/selection.hpp src/dequant.hpp hybrid/bulk_matrix.hpp
	mkdir -p build/hybrid
	hipcc -std=c++20 -O3 -DSIN_BULK -DSIN_SPAN -DSIN_EXPERT16 --offload-arch=gfx1151 -shared -fPIC $< -o $@
build/hybrid/four-span.so: hybrid/four.hip hybrid/iq4.hpp hybrid/hc4.hpp hybrid/pipeline.hip hybrid/recall.hpp hybrid/routes.hpp hybrid/project.hip src/jobs.hpp src/selection.hpp src/dequant.hpp hybrid/qsa.hpp hybrid/bulk_matrix.hpp
	mkdir -p build/hybrid
	hipcc -std=c++20 -O3 -DSIN_BULK -DSIN_LONG -DSIN_QSA -DSIN_SPAN --offload-arch=gfx1151 -shared -fPIC $< -o $@
build/hybrid/four-expert.so: hybrid/four.hip hybrid/iq4.hpp hybrid/hc4.hpp hybrid/pipeline.hip hybrid/recall.hpp hybrid/routes.hpp hybrid/project.hip src/jobs.hpp src/selection.hpp src/dequant.hpp hybrid/qsa.hpp hybrid/bulk_matrix.hpp
	mkdir -p build/hybrid
	hipcc -std=c++20 -O3 -DSIN_BULK -DSIN_LONG -DSIN_QSA -DSIN_SPAN -DSIN_EXPERT16 --offload-arch=gfx1151 -shared -fPIC $< -o $@

.PHONY: quad
quad: hybrid-hip build/hybrid/pipeline-quad.so build/hybrid/four-quad.so build/hybrid/pipeline27-quad.so
build/hybrid/pipeline-quad.so: hybrid/pipeline.hip hybrid/recall.hpp hybrid/routes.hpp hybrid/twin27.hpp src/jobs.hpp hybrid/project.hip src/selection.hpp src/dequant.hpp
	mkdir -p build/hybrid
	hipcc -std=c++20 -O3 -DSIN_BULK -DSIN_QUAD --offload-arch=gfx1151 -shared -fPIC $< -o $@
build/hybrid/four-quad.so: hybrid/four.hip hybrid/fan.hpp hybrid/iq4.hpp hybrid/hc4.hpp hybrid/pipeline.hip hybrid/recall.hpp hybrid/routes.hpp hybrid/twin27.hpp hybrid/project.hip src/jobs.hpp src/selection.hpp src/dequant.hpp hybrid/qsa.hpp
	mkdir -p build/hybrid
	hipcc -std=c++20 -O3 -DSIN_BULK -DSIN_QUAD -DSIN_LONG -DSIN_QSA --offload-arch=gfx1151 -shared -fPIC $< -o $@
build/hybrid/pipeline27-quad.so: hybrid/pipeline.hip hybrid/recall.hpp hybrid/twin27.hpp hybrid/project.hip src/selection.hpp src/dequant.hpp src/jobs.hpp
	mkdir -p build/hybrid
	hipcc -std=c++20 -O3 -DSIN_BULK -DSIN_QUAD -DSIN_DENSE27 -DSIN_TWIN27 --offload-arch=gfx1151 -shared -fPIC $< -o $@

.PHONY: fan-test-build
fan-test-build: quad build/hybrid/four-control.so build/hybrid/four-unroll.so
build/hybrid/four-control.so: hybrid/four.hip hybrid/fan.hpp hybrid/iq4.hpp hybrid/hc4.hpp hybrid/pipeline.hip hybrid/recall.hpp hybrid/routes.hpp hybrid/twin27.hpp hybrid/project.hip src/jobs.hpp src/selection.hpp src/dequant.hpp hybrid/qsa.hpp
	mkdir -p build/hybrid
	hipcc -std=c++20 -O3 -DSIN_BULK -DSIN_QUAD -DSIN_FAN_CONTROL -DSIN_LONG -DSIN_QSA --offload-arch=gfx1151 -shared -fPIC $< -o $@
build/hybrid/four-unroll.so: hybrid/four.hip hybrid/fan.hpp hybrid/iq4.hpp hybrid/hc4.hpp hybrid/pipeline.hip hybrid/recall.hpp hybrid/routes.hpp hybrid/twin27.hpp hybrid/project.hip src/jobs.hpp src/selection.hpp src/dequant.hpp hybrid/qsa.hpp
	mkdir -p build/hybrid
	hipcc -std=c++20 -O3 -DSIN_BULK -DSIN_QUAD -DSIN_FAN_HEADS=1 -DSIN_LONG -DSIN_QSA --offload-arch=gfx1151 -shared -fPIC $< -o $@

.PHONY: prism-test-build
prism-test-build: quad build/hybrid/pipeline-prism.so build/hybrid/four-prism.so
build/hybrid/pipeline-prism.so: hybrid/pipeline.hip hybrid/recall.hpp hybrid/routes.hpp hybrid/twin27.hpp src/jobs.hpp hybrid/project.hip src/selection.hpp src/dequant.hpp experimental/forge/prism.hpp
	mkdir -p build/hybrid
	hipcc -std=c++20 -O3 -DSIN_BULK -DSIN_QUAD -DSIN_PRISM --offload-arch=gfx1151 -shared -fPIC $< -o $@
build/hybrid/four-prism.so: hybrid/four.hip hybrid/fan.hpp hybrid/iq4.hpp hybrid/hc4.hpp hybrid/pipeline.hip hybrid/recall.hpp hybrid/routes.hpp hybrid/twin27.hpp hybrid/project.hip src/jobs.hpp src/selection.hpp src/dequant.hpp hybrid/qsa.hpp experimental/forge/prism.hpp
	mkdir -p build/hybrid
	hipcc -std=c++20 -O3 -DSIN_BULK -DSIN_QUAD -DSIN_PRISM -DSIN_LONG -DSIN_QSA --offload-arch=gfx1151 -shared -fPIC $< -o $@

.PHONY: elastic
elastic: quad build/hybrid/four-elastic.so build/hybrid/pipeline-elastic.so
build/hybrid/pipeline-elastic.so: hybrid/pipeline.hip hybrid/recall.hpp hybrid/routes.hpp hybrid/twin27.hpp src/jobs.hpp hybrid/project.hip src/selection.hpp src/dequant.hpp
	mkdir -p build/hybrid
	hipcc -std=c++20 -O3 -DSIN_BULK -DSIN_QUAD -DSIN_ELASTIC --offload-arch=gfx1151 -shared -fPIC $< -o $@
build/hybrid/four-elastic.so: hybrid/four.hip hybrid/fan.hpp hybrid/iq4.hpp hybrid/hc4.hpp hybrid/pipeline.hip hybrid/recall.hpp hybrid/routes.hpp hybrid/twin27.hpp hybrid/project.hip src/jobs.hpp src/selection.hpp src/dequant.hpp hybrid/qsa.hpp
	mkdir -p build/hybrid
	hipcc -std=c++20 -O3 -DSIN_BULK -DSIN_QUAD -DSIN_ELASTIC -DSIN_LONG -DSIN_QSA --offload-arch=gfx1151 -shared -fPIC $< -o $@

.PHONY: jet
jet: hybrid-hip build/hybrid/four-quad.so build/hybrid/four-jet.so
build/hybrid/four-jet.so: hybrid/four.hip hybrid/fan.hpp hybrid/iq4.hpp hybrid/hc4.hpp hybrid/pipeline.hip hybrid/recall.hpp hybrid/routes.hpp hybrid/twin27.hpp hybrid/project.hip src/jobs.hpp src/selection.hpp src/dequant.hpp hybrid/qsa.hpp
	mkdir -p build/hybrid
	hipcc -std=c++20 -O3 -DSIN_BULK -DSIN_QUAD -DSIN_JET -DSIN_LONG -DSIN_QSA --offload-arch=gfx1151 -shared -fPIC $< -o $@

.PHONY: ignition
ignition: jet build/hybrid/four-elastic.so build/hybrid/four-ignition.so
build/hybrid/four-ignition.so: hybrid/four.hip hybrid/fan.hpp hybrid/iq4.hpp hybrid/hc4.hpp hybrid/pipeline.hip hybrid/recall.hpp hybrid/routes.hpp hybrid/twin27.hpp hybrid/project.hip src/jobs.hpp src/selection.hpp src/dequant.hpp hybrid/qsa.hpp
	mkdir -p build/hybrid
	hipcc -std=c++20 -O3 -DSIN_BULK -DSIN_QUAD -DSIN_JET -DSIN_ELASTIC -DSIN_LONG -DSIN_QSA --offload-arch=gfx1151 -shared -fPIC $< -o $@

.PHONY: fractal
fractal: hybrid-hip build/hybrid/four-quad.so build/hybrid/four-fractal.so
build/hybrid/four-fractal.so: experimental/warp/tree.hip hybrid/four.hip hybrid/fan.hpp hybrid/iq4.hpp hybrid/hc4.hpp hybrid/pipeline.hip hybrid/recall.hpp hybrid/routes.hpp hybrid/twin27.hpp hybrid/project.hip src/jobs.hpp src/selection.hpp src/dequant.hpp hybrid/qsa.hpp
	mkdir -p build/hybrid
	hipcc -std=c++20 -O3 -DSIN_BULK -DSIN_QUAD -DSIN_ELASTIC -DSIN_LONG -DSIN_QSA --offload-arch=gfx1151 -shared -fPIC $< -o $@

.PHONY: sieve
sieve: hybrid-hip distribution build/hybrid/four-quad.so build/hybrid/four-sieve.so
build/hybrid/four-sieve.so: hybrid/four.hip experimental/warp/sieve.hpp hybrid/fan.hpp hybrid/iq4.hpp hybrid/hc4.hpp hybrid/pipeline.hip hybrid/recall.hpp hybrid/routes.hpp hybrid/twin27.hpp hybrid/project.hip src/jobs.hpp src/selection.hpp src/dequant.hpp hybrid/qsa.hpp
	mkdir -p build/hybrid
	hipcc -std=c++20 -O3 -DSIN_BULK -DSIN_QUAD -DSIN_SIEVE -DSIN_LONG -DSIN_QSA --offload-arch=gfx1151 -shared -fPIC $< -o $@

.PHONY: titan
titan: hybrid-hip distribution build/hybrid/four-quad.so build/hybrid/four-titan.so build/hybrid/four-titan-fine.so
build/hybrid/four-titan.so: hybrid/four.hip experimental/warp/titan.hpp experimental/warp/titan_probe.hpp experimental/warp/titan_matrix.hpp hybrid/fan.hpp hybrid/iq4.hpp hybrid/hc4.hpp hybrid/pipeline.hip hybrid/recall.hpp hybrid/routes.hpp hybrid/twin27.hpp hybrid/project.hip src/jobs.hpp src/selection.hpp src/dequant.hpp hybrid/qsa.hpp
	mkdir -p build/hybrid
	hipcc -std=c++20 -O3 -DSIN_BULK -DSIN_QUAD -DSIN_JET -DSIN_TITAN -DSIN_LONG -DSIN_QSA --offload-arch=gfx1151 -shared -fPIC $< -o $@

build/hybrid/four-titan-fine.so: hybrid/four.hip experimental/warp/titan.hpp experimental/warp/titan_probe.hpp experimental/warp/titan_matrix.hpp hybrid/fan.hpp hybrid/iq4.hpp hybrid/hc4.hpp hybrid/pipeline.hip hybrid/recall.hpp hybrid/routes.hpp hybrid/twin27.hpp hybrid/project.hip src/jobs.hpp src/selection.hpp src/dequant.hpp hybrid/qsa.hpp
	mkdir -p build/hybrid
	hipcc -std=c++20 -O3 -DSIN_BULK -DSIN_QUAD -DSIN_JET -DSIN_TITAN -DSIN_TITAN_FINE -DSIN_LONG -DSIN_QSA --offload-arch=gfx1151 -shared -fPIC $< -o $@

.PHONY: crucible
crucible: jet distribution build/hybrid/four-crucible.so build/hybrid/four-vector.so
build/hybrid/four-crucible.so: hybrid/four.hip experimental/warp/crucible.hpp hybrid/fan.hpp hybrid/iq4.hpp hybrid/hc4.hpp hybrid/pipeline.hip hybrid/recall.hpp hybrid/routes.hpp hybrid/twin27.hpp hybrid/project.hip src/jobs.hpp src/selection.hpp src/dequant.hpp hybrid/qsa.hpp
	mkdir -p build/hybrid
	hipcc -std=c++20 -O3 -DSIN_BULK -DSIN_QUAD -DSIN_JET -DSIN_CRUCIBLE -DSIN_LONG -DSIN_QSA --offload-arch=gfx1151 -shared -fPIC $< -o $@

build/hybrid/four-vector.so: hybrid/four.hip experimental/warp/crucible.hpp experimental/warp/vector.hpp hybrid/fan.hpp hybrid/iq4.hpp hybrid/hc4.hpp hybrid/pipeline.hip hybrid/recall.hpp hybrid/routes.hpp hybrid/twin27.hpp hybrid/project.hip src/jobs.hpp src/selection.hpp src/dequant.hpp hybrid/qsa.hpp
	mkdir -p build/hybrid
	hipcc -std=c++20 -O3 -DSIN_BULK -DSIN_QUAD -DSIN_JET -DSIN_CRUCIBLE -DSIN_VECTOR -DSIN_LONG -DSIN_QSA --offload-arch=gfx1151 -shared -fPIC $< -o $@

# Public contribution lanes. Keep device tests off hosted CI; never run untrusted
# fork code on a maintainer's workstation or a persistent self-hosted runner.
.PHONY: check check-repo check-halo
check: check-repo check-cpu hybrid-test wave32-test
check-repo:
	bash scripts/check-repo.sh
check-halo: build/hybrid/four-long.so
	python3 -B -m hybrid.test_delta --hip
	python3 -B -m experimental.forge.index build/hybrid/four-long.so
	python3 -B scripts/halo-summary.py

.PHONY: ghost
ghost: jet build/hybrid/four-ghost.so
build/hybrid/four-ghost.so: experimental/warp/ghost.hip hybrid/four.hip hybrid/fan.hpp hybrid/iq4.hpp hybrid/hc4.hpp hybrid/pipeline.hip hybrid/recall.hpp hybrid/routes.hpp hybrid/twin27.hpp hybrid/project.hip src/jobs.hpp src/selection.hpp src/dequant.hpp hybrid/qsa.hpp
	mkdir -p build/hybrid
	hipcc -std=c++20 -O3 -DSIN_BULK -DSIN_QUAD -DSIN_JET -DSIN_LONG -DSIN_QSA --offload-arch=gfx1151 -shared -fPIC $< -o $@

.PHONY: ghost-learned
ghost-learned: ghost build/hybrid/learned.so
build/hybrid/learned.so: experimental/warp/learned/head.cpp
	mkdir -p build/hybrid
	g++ -std=c++17 -O3 -march=znver5 -fopenmp-simd -Wall -Wextra -Werror -fPIC -shared $< -o $@
build/ghost/test: experimental/warp/learned/test_head.cpp experimental/warp/learned/head.cpp
	mkdir -p build/ghost
	g++ -std=c++17 -O2 -fopenmp-simd -Wall -Wextra -Werror $< -o $@

.PHONY: ghost-pool
ghost-pool: ghost build/hybrid/pool.so
build/hybrid/pool.so: experimental/warp/pool/rank.cpp
	mkdir -p build/hybrid
	g++ -std=c++17 -O3 -Wall -Wextra -Werror -fPIC -shared $< -o $@
build/ghost/test-pool: experimental/warp/pool/test_rank.cpp experimental/warp/pool/rank.cpp
	mkdir -p build/ghost
	g++ -std=c++17 -O2 -Wall -Wextra -Werror $< -o $@

.PHONY: ghost-live
ghost-live: ignition build/hybrid/four-live.so
build/hybrid/four-live.so: experimental/warp/live/live.hpp $(wildcard hybrid/*.hip hybrid/*.hpp src/*.hpp)
	mkdir -p build/hybrid
	hipcc -std=c++20 -O3 -DSIN_BULK -DSIN_QUAD -DSIN_JET -DSIN_LONG -DSIN_QSA -DSIN_LIVE --offload-arch=gfx1151 -shared -fPIC hybrid/four.hip -o $@
.PHONY: ghost-access
ghost-access: ghost-live build/hybrid/live-access.so
build/hybrid/live-access.so: experimental/warp/live/access.hip experimental/warp/live/live.hpp $(wildcard hybrid/*.hip hybrid/*.hpp src/*.hpp)
	mkdir -p build/hybrid
	hipcc -std=c++20 -O3 -DSIN_BULK -DSIN_QUAD -DSIN_JET -DSIN_LONG -DSIN_QSA -DSIN_LIVE --offload-arch=gfx1151 -shared -fPIC $< -o $@

.PHONY: titan2
titan2: jet build/hybrid/four-titan-fine.so $(addprefix build/hybrid/four-,stripe.so census.so census-stripe.so)
build/hybrid/four-stripe.so: T2FLAGS = -DSIN_STRIPE -DSIN_VECTOR
build/hybrid/four-census.so: T2FLAGS = -DSIN_CENSUS -DSIN_TITAN -DSIN_TITAN_FINE
build/hybrid/four-census-stripe.so: T2FLAGS = -DSIN_CENSUS -DSIN_STRIPE -DSIN_VECTOR
build/hybrid/four-stripe.so build/hybrid/four-census.so build/hybrid/four-census-stripe.so: hybrid/four.hip $(wildcard hybrid/*.hpp hybrid/*.hip src/*.hpp experimental/warp/*.hpp)
	mkdir -p build/hybrid
	hipcc -std=c++20 -O3 -DSIN_BULK -DSIN_QUAD -DSIN_JET -DSIN_LONG -DSIN_QSA $(T2FLAGS) --offload-arch=gfx1151 -shared -fPIC $< -o $@

.PHONY: titan3
TITAN3 := $(addprefix build/hybrid/four-,carry.so carry-census.so panel16.so panel16-census.so)
titan3: jet build/hybrid/four-census.so $(TITAN3)
build/hybrid/four-carry-census.so build/hybrid/four-panel16-census.so: TRACE3 = -DSIN_CENSUS
build/hybrid/four-carry.so build/hybrid/four-carry-census.so: ARM3 = -DSIN_CARRY
build/hybrid/four-panel16.so build/hybrid/four-panel16-census.so: ARM3 = -DSIN_PANEL16
$(TITAN3): hybrid/four.hip experimental/warp/titan3/carry.hpp $(wildcard hybrid/*.hpp hybrid/*.hip src/*.hpp)
	mkdir -p build/hybrid
	hipcc -std=c++20 -O3 -DSIN_BULK -DSIN_QUAD -DSIN_JET -DSIN_LONG -DSIN_QSA $(ARM3) $(TRACE3) --offload-arch=gfx1151 -shared -fPIC $< -o $@

.PHONY: quad-long
quad-long: hybrid-hip build/hybrid/pipeline-long-quad.so build/hybrid/pipeline27-long-quad.so
build/hybrid/pipeline27-long-quad.so: LONG_QUAD_FLAGS=-DSIN_DENSE27 -DSIN_TWIN27
build/hybrid/pipeline-long-quad.so build/hybrid/pipeline27-long-quad.so: hybrid/pipeline.hip $(wildcard hybrid/*.hpp hybrid/*.hip src/*.hpp)
	mkdir -p build/hybrid
	hipcc -std=c++20 -O3 -DSIN_LONG -DSIN_BULK -DSIN_QUAD $(LONG_QUAD_FLAGS) --offload-arch=gfx1151 -shared -fPIC $< -o $@

.PHONY: cascade
CASCADE_ARMS := ignition jet2 scatter pairscatter wide
CASCADE_LIBS := $(addprefix build/hybrid/four-cs-,$(addsuffix .so,$(CASCADE_ARMS) $(addsuffix -audit,$(CASCADE_ARMS))))
cascade: ignition $(CASCADE_LIBS)
CS_jet2 = -DSIN_JET2
CS_scatter = -DSIN_CASCADE
CS_pairscatter = -DSIN_JET2 -DSIN_CASCADE
CS_wide = -DSIN_SCATTER_WIDE
$(CASCADE_LIBS): build/hybrid/four-cs-%.so: hybrid/four.hip experimental/warp/cascade/reduce.hpp $(wildcard hybrid/*.hpp hybrid/*.hip src/*.hpp)
	mkdir -p build/hybrid
	hipcc -std=c++20 -O3 -DSIN_BULK -DSIN_QUAD -DSIN_JET -DSIN_ELASTIC -DSIN_LONG -DSIN_QSA $(CS_$(subst -audit,,$*)) $(if $(findstring -audit,$*),-DSIN_CENSUS) --offload-arch=gfx1151 -shared -fPIC $< -o $@

.PHONY: warp-wide surge panel12 warp-report warp-gate
warp-wide: ignition build/hybrid/four-cs-wide.so
surge panel12: warp-wide build/hybrid/four-cs-wide-audit.so
surge: build/hybrid/four-surge.so build/hybrid/four-surge-audit.so
panel12: build/hybrid/four-panel12.so build/hybrid/four-panel12-audit.so
WIDE_TESTS := $(addprefix build/hybrid/four-,$(addsuffix .so,surge surge-audit panel12 panel12-audit))
WIDE_surge = -DSIN_SURGE
WIDE_panel12 = -DSIN_EVOLVE12
$(WIDE_TESTS): build/hybrid/four-%.so: hybrid/four.hip experimental/warp/cascade/reduce.hpp $(wildcard hybrid/*.hip hybrid/*.hpp src/*.hpp)
	mkdir -p build/hybrid
	hipcc -std=c++20 -O3 -DSIN_BULK -DSIN_QUAD -DSIN_JET -DSIN_ELASTIC -DSIN_LONG -DSIN_QSA -DSIN_SCATTER_WIDE $(WIDE_$(subst -audit,,$*)) $(if $(findstring -audit,$*),-DSIN_CENSUS) --offload-arch=gfx1151 -shared -fPIC $< -o $@

warp-report:
	python3 -B -m experimental.warp.qualify.gate
warp-gate:
	python3 -B -m experimental.warp.qualify.gate --require-general

.PHONY: velocity
VELOCITY_ARMS := octave relay breeze
VELOCITY_LIBS := $(addprefix build/hybrid/four-v-,$(addsuffix .so,$(VELOCITY_ARMS) $(addsuffix -audit,$(VELOCITY_ARMS))))
velocity: warp-wide build/hybrid/four-cs-wide-audit.so $(VELOCITY_LIBS)
VEL_octave = -DSIN_OCTAVE
VEL_relay = -DSIN_MOE_SCATTER
VEL_breeze = -DSIN_BREEZE
$(VELOCITY_LIBS): build/hybrid/four-v-%.so: hybrid/four.hip experimental/warp/cascade/reduce.hpp $(wildcard experimental/warp/velocity/*.hpp hybrid/*.hip hybrid/*.hpp src/*.hpp)
	mkdir -p build/hybrid
	hipcc -std=c++20 -O3 -DSIN_BULK -DSIN_QUAD -DSIN_JET -DSIN_ELASTIC -DSIN_LONG -DSIN_QSA -DSIN_SCATTER_WIDE $(VEL_$(subst -audit,,$*)) $(if $(findstring -audit,$*),-DSIN_CENSUS) --offload-arch=gfx1151 -shared -fPIC $< -o $@

.PHONY: vector2
SOLO_LIBS := build/hybrid/four-solo.so build/hybrid/four-solo-audit.so
vector2: warp-wide build/hybrid/four-cs-wide-audit.so $(SOLO_LIBS)
$(SOLO_LIBS): hybrid/four.hip experimental/warp/vector2/solo.hpp experimental/warp/cascade/reduce.hpp $(wildcard hybrid/*.hip hybrid/*.hpp src/*.hpp)
	mkdir -p build/hybrid
	hipcc -std=c++20 -O3 -DSIN_BULK -DSIN_QUAD -DSIN_JET -DSIN_ELASTIC -DSIN_LONG -DSIN_QSA -DSIN_SCATTER_WIDE -DSIN_SOLO $(if $(findstring -audit,$@),-DSIN_CENSUS) --offload-arch=gfx1151 -shared -fPIC $< -o $@

.PHONY: fusion
FUSION_LIBS := build/hybrid/four-fusion.so build/hybrid/four-fusion-audit.so
fusion: warp-wide build/hybrid/four-cs-wide-audit.so $(FUSION_LIBS)
$(FUSION_LIBS): hybrid/four.hip experimental/warp/fusion/residual.hpp experimental/warp/cascade/reduce.hpp $(wildcard hybrid/*.hip hybrid/*.hpp src/*.hpp)
	mkdir -p build/hybrid
	hipcc -std=c++20 -O3 -DSIN_BULK -DSIN_QUAD -DSIN_JET -DSIN_ELASTIC -DSIN_LONG -DSIN_QSA -DSIN_SCATTER_WIDE -DSIN_FUSION $(if $(findstring -audit,$@),-DSIN_CENSUS) --offload-arch=gfx1151 -shared -fPIC $< -o $@
