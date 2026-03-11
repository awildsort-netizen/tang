#!/usr/bin/env python
from scipy.optimize import differential_evolution
from typing import Generator, List, Tuple
import math
from dataclasses import dataclass
import random
import decimal
from functools import reduce
import json

def rawdiff(line: str):
    ords0 = [0] + [ord(c) for c in line]
    return [ords0[i] - ords0[i - 1] for i in range(1, len(ords0))]


def ring(i: int, *arr: list):
    return arr[i % len(arr)]


def angle_diff(a: float, b: float) -> float:
    diff = a - b
    while diff < -math.pi:
        diff += 2 * math.pi
    while diff > math.pi:
        diff -= 2 * math.pi
    return diff

def chrprint(c: float) -> str:
    rc = round(c)
    if 32 <= rc <= 126:
        return chr(rc)
    elif rc < 32:
        return '.'
    else:
        return '~'


@dataclass
class SparseCompressed:
    original: str
    compressed_data: dict
    reconstructed: str

    @property
    def sparsity_ratio(self) -> float:
        total = sum(len(level) for level in self.compressed_data['sparse_cf'])
        nonzero = sum(1 for level in self.compressed_data['sparse_cf'] for sign, cf in level if sign != 0)
        return nonzero / total if total > 0 else 0

    @property
    def compression_info(self) -> str:
        total_coeffs = sum(len(level) for level in self.compressed_data['sparse_cf'])
        nonzero = sum(1 for level in self.compressed_data['sparse_cf'] for sign, cf in level if sign != 0)
        orig_len = self.compressed_data['original_length']
        return f"len={orig_len}, coeffs={total_coeffs}, nonzero={nonzero}, sparsity={1-self.sparsity_ratio:.1%}"

    def __str__(self):
        return f"original: '{self.original}' -> {self.compression_info} -> reconstructed: '{self.reconstructed}'"


def build_markov_model(text: str, order: int = 2) -> dict:
    """Build Markov transition counts from text."""
    model = {}
    if len(text) < order:
        return model
    
    for i in range(len(text) - order):
        context = tuple(ord(text[j]) for j in range(i, i + order))
        next_byte = ord(text[i + order])
        if context not in model:
            model[context] = {}
        model[context][next_byte] = model[context].get(next_byte, 0) + 1
    
    return model

def predict_next(model: dict, context: tuple) -> int:
    """Predict next byte given context, return most likely or 0."""
    if context in model and model[context]:
        return max(model[context], key=model[context].get)
    return 0  # default prediction

def compute_residuals(text: str, model: dict, order: int = 2) -> List[int]:
    """Compute residuals: actual - predicted."""
    residuals = []
    context = (0,) * order  # initial context
    
    for i, char in enumerate(text):
        actual = ord(char)
        predicted = predict_next(model, context)
        residual = actual - predicted
        residuals.append(residual)
        
        # Update context
        if i + order < len(text):
            context = tuple(ord(text[j]) for j in range(i, i + order))
    
    return residuals

def reconstruct_from_residuals(residuals: List[int], model: dict, order: int = 2) -> str:
    """Reconstruct text from residuals + predictions."""
    text = []
    context = (0,) * order
    
    for residual in residuals:
        predicted = predict_next(model, context)
        actual = predicted + residual
        # Clamp to valid byte range
        actual = max(0, min(255, actual))
        text.append(chr(actual))
        
        # Update context with actual
        if len(text) >= order:
            context = tuple(ord(text[-j]) for j in range(order, 0, -1))
    
    return ''.join(text)

def continued_fraction(x: float, max_depth: int = 10) -> List[int]:
    """Compute continued fraction representation of x, truncated to max_depth."""
    if x == 0:
        return [0]
    cf = []
    for _ in range(max_depth):
        integer_part = math.floor(x)
        cf.append(integer_part)
        fractional_part = x - integer_part
        if fractional_part == 0:
            break
        x = 1 / fractional_part
    return cf

def continued_fraction_to_float(cf: List[int]) -> float:
    """Convert continued fraction back to float."""
    if not cf:
        return 0.0
    result = cf[-1]
    for i in range(len(cf) - 2, -1, -1):
        result = cf[i] + 1 / result
    return result

def next_power_of_2(n: int) -> int:
    return 1 << (n - 1).bit_length()

def haar_wavelet_transform(signal: List[float]) -> Tuple[List[float], List[float]]:
    """Single level Haar wavelet transform."""
    n = len(signal)
    averages = []
    details = []
    for i in range(0, n, 2):
        avg = (signal[i] + signal[i+1]) / 2
        det = (signal[i] - signal[i+1]) / 2
        averages.append(avg)
        details.append(det)
    return averages, details

def multi_level_haar(signal: List[float], levels: int) -> List[List[float]]:
    """Multi-level Haar wavelet transform."""
    # Pad to next power of 2
    n_pad = next_power_of_2(len(signal))
    signal = signal + [signal[-1]] * (n_pad - len(signal))
    
    coeffs = []
    current = signal
    for level in range(levels):
        if len(current) < 2:
            break
        avg, det = haar_wavelet_transform(current)
        coeffs.append(det)  # Details at this level
        current = avg  # Continue with averages
    coeffs.append(current)  # Final averages
    coeffs.reverse()  # Start with coarsest
    return coeffs

def inverse_haar_wavelet(averages: List[float], details: List[float]) -> List[float]:
    """Inverse single level Haar wavelet transform."""
    signal = []
    for i in range(len(averages)):
        signal.append(averages[i] + details[i])
        signal.append(averages[i] - details[i])
    return signal

def inverse_multi_level_haar(coeffs: List[List[float]]) -> List[float]:
    """Inverse multi-level Haar wavelet transform."""
    signal = coeffs[0]  # Start with coarsest averages
    for level in range(1, len(coeffs)):
        signal = inverse_haar_wavelet(signal, coeffs[level])
    return signal

def threshold_coeffs(coeffs: List[List[float]], threshold: float) -> List[List[float]]:
    """Threshold coefficients to create sparsity."""
    sparse_coeffs = []
    for level in coeffs:
        sparse_level = [c if abs(c) >= threshold else 0.0 for c in level]
        sparse_coeffs.append(sparse_level)
    return sparse_coeffs

def sparsify_with_cf(coeffs: List[List[float]], cf_depth: int = 5) -> List[List[Tuple[int, List[int]]]]:
    """Represent nonzero coefficients with continued fractions."""
    sparse_cf = []
    for level in coeffs:
        level_cf = []
        for c in level:
            if c == 0:
                level_cf.append((0, []))
            else:
                sign = 1 if c >= 0 else -1
                cf = continued_fraction(abs(c), cf_depth)
                level_cf.append((sign, cf))
        sparse_cf.append(level_cf)
    return sparse_cf

def reconstruct_from_cf(sparse_cf: List[List[Tuple[int, List[int]]]]) -> List[List[float]]:
    """Reconstruct coefficients from continued fraction representation."""
    coeffs = []
    for level in sparse_cf:
        level_coeffs = []
        for sign, cf in level:
            if sign == 0:
                level_coeffs.append(0.0)
            else:
                val = continued_fraction_to_float(cf)
                level_coeffs.append(sign * val)
        coeffs.append(level_coeffs)
    return coeffs

def compress_string(s: str, levels: int = 3, threshold: float = 1.0, cf_depth: int = 5, markov_order: int = 1) -> dict:
    """Compress string using Markov prediction + sparse wavelet + continued fractions."""
    # Build Markov model
    model = build_markov_model(s, markov_order)
    
    # Compute residuals
    residuals = compute_residuals(s, model, markov_order)
    
    # Convert to float signal (residuals are already centered around 0)
    signal = [float(r) for r in residuals]
    
    # Multi-level Haar
    coeffs = multi_level_haar(signal, levels)
    
    # Threshold for sparsity
    sparse_coeffs = threshold_coeffs(coeffs, threshold)
    
    # Represent with continued fractions
    sparse_cf = sparsify_with_cf(sparse_coeffs, cf_depth)
    
    return {
        'original_length': len(s),
        'markov_order': markov_order,
        'markov_model': model,
        'levels': levels,
        'threshold': threshold,
        'cf_depth': cf_depth,
        'sparse_cf': sparse_cf
    }

def decompress_string(compressed: dict) -> str:
    """Decompress string from sparse representation."""
    model = compressed['markov_model']
    markov_order = compressed['markov_order']
    
    # Reconstruct coefficients
    coeffs = reconstruct_from_cf(compressed['sparse_cf'])
    
    # Inverse wavelet
    residuals_float = inverse_multi_level_haar(coeffs)
    
    # Convert back to int residuals (round to nearest)
    residuals = [int(round(r)) for r in residuals_float]
    
    # Reconstruct text from residuals
    text = reconstruct_from_residuals(residuals, model, markov_order)
    
    # Truncate to original length
    return text[:compressed['original_length']]


def compress_line(line: str) -> SparseCompressed:
    compressed_data = compress_string(line, threshold=0.0, cf_depth=20)  # Make more lossless
    reconstructed = decompress_string(compressed_data)
    return SparseCompressed(line, compressed_data, reconstructed)


def work(line: str):
    if not line.strip():
        return
    comp = compress_line(line)
    print(f"line: {line}")
    print(f"  comp: {comp.compression_info}")
    print(f"  rebx: {comp.reconstructed}")
    print()


def main(lines):
    for i, line in enumerate(lines):
        work(line)

if __name__ == "__main__":
    import sys
    file = ring(1, __file__, *sys.argv)
    lines = open(file).read().splitlines()
    main(lines[:5])
