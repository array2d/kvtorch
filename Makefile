PYTHON ?= python3
KVSPACE_SOURCE ?= $(CURDIR)/../kvspace
KVSPACE_LIBRARY ?= $(KVSPACE_SOURCE)/build
PROCESSES ?= 2
BACKEND ?= nccl
RUN ?= /tmp/kvtest_run
export KVSPACE_LIBRARY
export PYTHONPATH := $(CURDIR):$(KVSPACE_SOURCE)/bindings/py:$(PYTHONPATH)
export PYTHONDONTWRITEBYTECODE := 1
export OMP_NUM_THREADS := 1
export CUBLAS_WORKSPACE_CONFIG := :4096:8

.PHONY: test
test:
	$(PYTHON) -m tutorial.1-ddp-vit.initializer $(RUN) $(PROCESSES)
	$(PYTHON) -m tutorial.1-ddp-vit.dataloader $(RUN) &
	$(PYTHON) -m tutorial.1-ddp-vit.reinforcement_learning $(RUN) &
	$(PYTHON) -m tutorial.1-ddp-vit.checkpoint $(RUN) &
	torchrun --standalone --nproc-per-node=$(PROCESSES) -m tutorial.1-ddp-vit.training $(RUN) $(BACKEND)
	wait
