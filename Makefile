PYTHON ?= python3
KVSPACE_SOURCE ?= $(CURDIR)/../kvspace
KVSPACE_LIBRARY ?= $(KVSPACE_SOURCE)/build
PROCESSES ?= 2
BACKEND ?= nccl
export KVSPACE_LIBRARY
export PYTHONPATH := $(CURDIR):$(KVSPACE_SOURCE)/bindings/py:$(PYTHONPATH)
export PYTHONDONTWRITEBYTECODE := 1
export OMP_NUM_THREADS := 1
export CUBLAS_WORKSPACE_CONFIG := :4096:8

.PHONY: build test
build:
	cmake -S "$(KVSPACE_SOURCE)" -B "$(KVSPACE_LIBRARY)" -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF
	cmake --build "$(KVSPACE_LIBRARY)" --target kvspace -j

test:
	$(PYTHON) tests/recovery.py --processes $(PROCESSES) --backend $(BACKEND)
