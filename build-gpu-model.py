#!/usr/bin/env python3
"""Build the GPU model for sayd: Parakeet TDT 0.6B v2 with 8-bit weights.

Usage: build-gpu-model.py SRC_DIR DST_DIR
SRC_DIR holds istupakov/parakeet-tdt-0.6b-v2-onnx (fp32). Only the encoder's
MatMul weights are quantized (MatMulNBits, 8 bits, block 32, symmetric); the
maths stays fp32, so everything runs on the GPU and accuracy is unchanged.
See bench/RESULTS.md.
"""
import logging, os, shutil, sys

import onnx
from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer

logging.getLogger("onnxruntime.quantization").setLevel(logging.WARNING)   # one line per op otherwise
logging.getLogger("onnxruntime.quantization.matmul_nbits_quantizer").setLevel(logging.WARNING)

src, dst = sys.argv[1], sys.argv[2]
tmp = dst + ".partial"
shutil.rmtree(tmp, ignore_errors=True)
os.makedirs(tmp)
for f in ("config.json", "vocab.txt", "nemo128.onnx", "decoder_joint-model.onnx"):
    shutil.copy(os.path.join(src, f), tmp)
q = MatMulNBitsQuantizer(onnx.load(os.path.join(src, "encoder-model.onnx")),
                         bits=8, block_size=32, is_symmetric=True)
q.process()
q.model.save_model_to_file(os.path.join(tmp, "encoder-model.onnx"), use_external_data_format=True)
os.rename(tmp, dst)     # only a complete model ever appears at DST_DIR
print("GPU model built:", dst)
