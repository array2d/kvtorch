PYTHON ?= python3
KVSPACE_SOURCE ?= $(CURDIR)/../kvspace
KVSPACE_LIBRARY ?= $(KVSPACE_SOURCE)/build
KVLANGXVALUE_SOURCE ?= $(CURDIR)/../kvlangxvalue
KVLANGXVALUE_BUILD ?= $(CURDIR)/build/kvlangxvalue
export KVLANGXVALUE_LIBRARY := $(KVLANGXVALUE_BUILD)/lib
HEAP_SOURCE ?= $(CURDIR)/../deepx-heap-cuda
HEAP_LIBRARY ?= $(HEAP_SOURCE)/build
# A source snapshot may place both header directories directly under dependencies.
DEPS := $(KVSPACE_SOURCE)/build/dependencies
ifeq ($(words $(wildcard $(DEPS)/blockmalloc/blockmalloc.h $(DEPS)/nestedslotboxmalloc/nestedslotboxmalloc.h)),2)
ifeq ($(wildcard $(DEPS)/include/blockmalloc/blockmalloc.h),)
KVSPACE_HEADERS := -DKVSPACE_blockmalloc_INCLUDE_DIRECTORY="$(DEPS)" -DKVSPACE_nestedslotboxmalloc_INCLUDE_DIRECTORY="$(DEPS)"
endif
endif
PROCESSES ?= 2
BACKEND ?= nccl
export KVSPACE_LIBRARY
export PYTHONPATH := $(CURDIR):$(KVSPACE_SOURCE)/bindings/py:$(KVLANGXVALUE_SOURCE)/bindings/py:$(HEAP_SOURCE)/bindings/py:$(PYTHONPATH)
export PYTHONDONTWRITEBYTECODE := 1
export OMP_NUM_THREADS := 1
export CUBLAS_WORKSPACE_CONFIG := :4096:8

.PHONY: build device test test-host test-frozen test-roles test-multinode
build:
	cmake -S "$(KVSPACE_SOURCE)" -B "$(KVSPACE_LIBRARY)" $(KVSPACE_HEADERS) -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF
	cmake --build "$(KVSPACE_LIBRARY)" --target kvspace -j
	cmake -S "$(KVLANGXVALUE_SOURCE)" -B "$(KVLANGXVALUE_BUILD)" -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF -DKVLANG_XVALUE_BUILD_KVI=OFF \
		-DKVLANG_KVSPACE_INCLUDE_DIRECTORY="$(KVSPACE_SOURCE)/include" -DKVLANG_KVSPACE_LIB_DIRECTORY="$(KVSPACE_LIBRARY)"
	cmake --build "$(KVLANGXVALUE_BUILD)" --target kvlang_xvalue -j

device:
	cmake -S "$(HEAP_SOURCE)" -B "$(HEAP_LIBRARY)" -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DBUILD_TESTING=OFF
	cmake --build "$(HEAP_LIBRARY)" --target deepx_heap_cuda -j

test:
	LD_LIBRARY_PATH="$(HEAP_LIBRARY):$$LD_LIBRARY_PATH" $(PYTHON) tests/recovery.py $(PROCESSES) $(BACKEND)

# Compare native and mapped CPU tensors under the same reproducible MKL kernels.
test-host:
	MKL_CBWR=COMPATIBLE $(PYTHON) tests/host.py

test-frozen:
	$(PYTHON) tests/frozen.py

test-roles:
	$(PYTHON) tests/roles.py

test-multinode:
	$(PYTHON) tests/multinode.py

.PHONY: test-shards
test-shards:
	$(PYTHON) tests/shards.py

.PHONY: test-inputs
test-inputs:
	$(PYTHON) tests/inputs.py

.PHONY: sync-control check-control test-cpu
sync-control:
	$(PYTHON) tools/sync_control.py --write

check-control:
	$(PYTHON) tools/sync_control.py

test-cpu: test-distributed-compute test-video test-benchmark check-control test-host test-frozen test-shards test-multinode test-roles test-inputs

.PHONY: test-distributed-compute
test-distributed-compute:
	$(PYTHON) tutorial/18-distributed-compute/main.py --crash

.PHONY: test-benchmark
test-benchmark:
	$(PYTHON) tests/benchmark.py

.PHONY: test-video test-video-ring test-video-reuse test-video-compare
test-video:
	$(PYTHON) tests/video.py

test-video-ring:
	LD_LIBRARY_PATH="$(HEAP_LIBRARY):$$LD_LIBRARY_PATH" $(PYTHON) tests/video_ring.py

test-video-reuse:
	LD_LIBRARY_PATH="$(HEAP_LIBRARY):$$LD_LIBRARY_PATH" $(PYTHON) tests/video_ring.py --synthetic

test-video-compare:
	LD_LIBRARY_PATH="$(HEAP_LIBRARY):$$LD_LIBRARY_PATH" $(PYTHON) tests/video_ring.py --compare

.PHONY: figures
figures:
	mkdir -p build/figures
	cd docs/figures && tectonic --untrusted --outdir ../../build/figures main.tex
	$(PYTHON) site/build.py --figures
