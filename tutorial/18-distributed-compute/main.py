import argparse
import os
import signal
import socket
from contextlib import contextmanager
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch.distributed import TCPStore

from kvtorch.kvspace import connect
from kvtorch.kvtorch import _value, allocate_tensor, write_tensor

ELEMENTS = 262144
OPERATIONS = {"multiply": torch.mul, "add": torch.add}


class Graph:
    def __init__(self, control, connection, directory):
        self.control = control
        self.connection = connection
        self.directory = directory
        self.locations = {}
        self.commands = [[], []]
        self.sources = {}

    def output(self, node):
        reference = f"/object/@uint64:{len(self.locations)}"
        self.locations[reference] = {node}
        return reference

    def put(self, tensor):
        if tensor.shape != (ELEMENTS,) or tensor.dtype != torch.int64 or tensor.device.type != "cpu":
            raise ValueError("expected a CPU int64 vector of length 262144")
        reference = self.output(0)
        self.sources[reference] = tensor
        return reference

    def require(self, node, reference):
        locations = self.locations[reference]
        if node not in locations:
            self.commands[1 - node].append(f"send {reference}")
            self.commands[node].append(f"receive {reference}")
            locations.add(node)

    def remote(self, node, operation, left, right):
        if node not in (0, 1) or operation not in OPERATIONS:
            raise ValueError((node, operation))
        self.require(node, left)
        self.require(node, right)
        output = self.output(node)
        self.commands[node].append(f"{operation} {output} {left} {right}")
        return output

    @contextmanager
    def get(self, reference):
        self.require(0, reference)
        self.control.set("commands", "\n".join(self.commands[1]))
        execute(self.directory, self.commands[0], self.connection, self.sources, False)
        self.control.wait(["finished"])
        with connect(self.directory) as kvspace:
            yield _value(kvspace, reference)


def compute(directory, operation, output, left, right, crash):
    with connect(directory) as kvspace:
        destination = _value(kvspace, output)
        first = _value(kvspace, left)
        second = _value(kvspace, right)
        if crash:
            half = slice(0, ELEMENTS // 2)
            OPERATIONS[operation](first[half], second[half], out=destination[half])
            os.kill(os.getpid(), signal.SIGKILL)
        OPERATIONS[operation](first, second, out=destination)


def launch(*arguments):
    worker = torch.multiprocessing.get_context("spawn").Process(target=compute, args=arguments)
    worker.start()
    worker.join()
    return worker.exitcode


def execute(directory, commands, connection, sources, crash):
    tasks = [command.split() for command in commands]
    with connect(directory, create=True) as kvspace:
        for reference, tensor in sources.items():
            write_tensor(kvspace, reference, tensor)
        for operation, output, *_ in tasks:
            if operation != "send":
                allocate_tensor(kvspace, output, (ELEMENTS,), torch.int64)

    with connection.makefile("rb") as incoming:
        for operation, output, *inputs in tasks:
            if operation in OPERATIONS:
                arguments = (directory, operation, output, *inputs)
                status = launch(*arguments, crash)
                crash = False
                if status == -signal.SIGKILL:
                    print(f"retry {output} after SIGKILL", flush=True)
                    status = launch(*arguments, False)
                if status:
                    raise RuntimeError(f"{operation} failed with exit code {status}")
                continue
            with connect(directory) as kvspace:
                body = kvspace.xvalue(output).body
                match operation:
                    case "send":
                        connection.sendall(body)
                        print(f"sent {output} bytes={len(body)}", flush=True)
                    case "receive":
                        if incoming.readinto(body) != len(body):
                            raise EOFError(output)
                    case _:
                        raise ValueError(operation)


def run(node, host, port, crash):
    control = TCPStore(host, port, 2, node == 0, timedelta(seconds=60))
    with TemporaryDirectory() as temporary:
        directory = Path(temporary) / "objects"
        if node == 1:
            address = host, int(control.get("port"))
            with socket.create_connection(address, timeout=60) as connection:
                commands = control.get("commands").decode().splitlines()
                execute(directory, commands, connection, {}, crash)
                control.set("finished", "1")
            return

        with socket.create_server((host, 0)) as listener:
            listener.settimeout(60)
            control.set("port", str(listener.getsockname()[1]))
            connection, peer = listener.accept()
        with connection:
            connection.settimeout(60)
            print(f"peer={peer[0]}", flush=True)
            graph = Graph(control, connection, directory)
            values = torch.arange(ELEMENTS)
            source = graph.put(values)
            square = graph.remote(1, "multiply", source, source)
            twice = graph.remote(0, "add", source, source)
            subtotal = graph.remote(1, "add", square, source)
            result = graph.remote(0, "add", subtotal, twice)
            with graph.get(result) as tensor:
                torch.testing.assert_close(tensor, values * values + 3 * values)
                print(f"PASS elements={tensor.numel()} sum={tensor.sum().item()}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--node", type=int, choices=(0, 1))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=29718)
    parser.add_argument("--crash", action="store_true")
    arguments = parser.parse_args()
    if arguments.node == 0 and arguments.crash:
        parser.error("--crash applies to node 1")
    if arguments.node is None:
        torch.multiprocessing.spawn(run, (arguments.host, arguments.port, arguments.crash), nprocs=2)
    else:
        run(arguments.node, arguments.host, arguments.port, arguments.crash)


if __name__ == "__main__":
    main()
