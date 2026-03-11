#!/usr/bin/env .venv/bin/python
import torch
import numpy as np
from typing import Callable


def ring[T](i: int, *arr: T) -> T:
    return arr[i % len(arr)]

def line_ords(line: str) -> list[int]:
    return [ord(c) for c in line]

def lines_ords(lines: list[str]) -> list[list[int]]:
    return [line_ords(line) for line in lines]

def pad(lines: list[list[int]]) -> list[list[int]]:
    maxlen = max(len(line) for line in lines)
    padded = [line + [0] * (maxlen - len(line)) for line in lines]
    return padded

def readfile(default=__file__) -> torch.Tensor:
    import sys
    file = ring(1, default, *sys.argv)
    lines = open(file).read().splitlines()
    padded_lines = pad(lines_ords(lines))
    return torch.tensor(padded_lines, dtype=torch.float32)

def funcs() -> list[Callable]:
    return [fn for fn in globals().values() if callable(fn)]

def strfunc(fn: Callable) -> str:
    import inspect
    sig = inspect.signature(fn)
    params = ", ".join(str(param.annotation) for param in sig.parameters.values())
    return f"{fn.__name__}: ({params})"

def main():
    tensor = readfile()
    print(f"Loaded tensor of shape: {tensor.shape}")
    print(tensor)

    print(*[strfunc(fn) for fn in funcs()], sep="\n")

if __name__ == "__main__":
    main()