PYTHON ?= python3
KVSPACE_SOURCE ?= $(CURDIR)/../kvspace
KVSPACE_LIBRARY ?= $(KVSPACE_SOURCE)/build
HEAP_SOURCE ?= $(CURDIR)/../deepx-heap-cuda
HEAP_LIBRARY ?= $(HEAP_SOURCE)/build
PROCESSES ?= 2
BACKEND ?= nccl
export KVSPACE_LIBRARY
export PYTHONPATH := $(CURDIR):$(KVSPACE_SOURCE)/bindings/py:$(PYTHONPATH)
export PYTHONDONTWRITEBYTECODE := 1
export OMP_NUM_THREADS := 1
export CUBLAS_WORKSPACE_CONFIG := :4096:8

.PHONY: build device test
build:
	cmake -S "$(KVSPACE_SOURCE)" -B "$(KVSPACE_LIBRARY)" -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF
	cmake --build "$(KVSPACE_LIBRARY)" --target kvspace -j

device:
	cmake -S "$(HEAP_SOURCE)" -B "$(HEAP_LIBRARY)" -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF
	cmake --build "$(HEAP_LIBRARY)" --target deepx_heap_cuda -j
	$(CC) -shared -o "$(HEAP_LIBRARY)/libdeepx_heap_cuda.so" -Wl,--whole-archive "$(HEAP_LIBRARY)/libdeepx_heap_cuda.a" -Wl,--no-whole-archive -lcuda -pthread

test:
	LD_LIBRARY_PATH="$(HEAP_LIBRARY):$$LD_LIBRARY_PATH" $(PYTHON) tests/recovery.py $(PROCESSES) $(BACKEND)
