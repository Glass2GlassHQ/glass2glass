# Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
# SPDX-License-Identifier: MPL-2.0

"""Convert OpenCV Zoo's YuNet ONNX model to the wired preview's int8 model."""

import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnx
from onnx import numpy_helper
from onnx2tf import convert
import tensorflow as tf

SIDE = 96
STRIDES = (8, 16, 32)
TENSORS = ("cls", "obj", "bbox")
INPUT_SHAPE = (1, SIDE, SIDE, 1)
SOURCE_SHA256 = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"
MODELS = Path(__file__).resolve().parent
SAMPLES = (
    MODELS.parent
    / "third_party/esp-tflite-micro/examples/person_detection/static_images/sample_images"
)


def convert_to_grayscale(source, destination):
    if hashlib.sha256(source.read_bytes()).hexdigest() != SOURCE_SHA256:
        raise ValueError("Expected OpenCV Zoo's face_detection_yunet_2023mar.onnx")

    model = onnx.load(source)
    first_conv = model.graph.node[0]
    weights = next(t for t in model.graph.initializer if t.name == first_conv.input[1])
    # A grayscale pixel replicated into BGR is equivalent to summing the weights.
    gray_weights = numpy_helper.to_array(weights).sum(axis=1, keepdims=True)
    weights.CopyFrom(numpy_helper.from_array(gray_weights, weights.name))
    shape = model.graph.input[0].type.tensor_type.shape.dim
    for dim, size in zip(shape, (1, 1, SIDE, SIDE)):
        dim.dim_value = size
    for output in model.graph.output:
        stride = int(output.name.rsplit("_", 1)[1])
        output.type.tensor_type.shape.dim[1].dim_value = (SIDE // stride) ** 2
    # The preview needs boxes and scores. Drop the five facial landmarks.
    names = [f"{kind}_{stride}" for kind in TENSORS for stride in STRIDES]
    reduced = onnx.utils.Extractor(model).extract_model(["input"], names)
    onnx.save(reduced, destination)


class PackedFaces(tf.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    @tf.function(input_signature=[tf.TensorSpec(INPUT_SHAPE, tf.float32, name="gray")])
    def infer(self, gray):
        outputs = dict(zip(self.model.output_names, self.model(gray, training=False)))
        # Give the probabilities more precision in the shared output scale.
        return tf.concat(
            [
                tf.concat(
                    [outputs[f"cls_{s}"] * 4, outputs[f"obj_{s}"] * 4, outputs[f"bbox_{s}"]],
                    axis=-1,
                )
                for s in STRIDES
            ],
            axis=1,
        )


def calibration():
    for number in range(10):
        sample = (SAMPLES / f"image{number}").read_bytes()
        image = np.frombuffer(sample, dtype=np.uint8).reshape(INPUT_SHAPE).astype(np.float32)
        for scale, bias in ((1, 0), (0.8, 15), (1.25, -15)):
            yield [np.clip(image * scale + bias, 0, 255)]
            yield [np.clip(image[:, :, ::-1, :] * scale + bias, 0, 255)]
    for luma in (0, 64, 128, 255):
        yield [np.full(INPUT_SHAPE, luma, np.float32)]
    yield [np.random.default_rng(42).uniform(0, 255, INPUT_SHAPE).astype(np.float32)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("onnx", type=Path)
    parser.add_argument("--output", type=Path, default=MODELS / "yunet-gray96-int8.tflite")
    args = parser.parse_args()
    with TemporaryDirectory() as temp:
        gray = Path(temp) / "gray.onnx"
        convert_to_grayscale(args.onnx, gray)
        model = convert(
            input_onnx_file_path=str(gray),
            output_folder_path=temp,
            disable_model_save=True,
            disable_strict_mode=True,
            not_use_onnxsim=True,
            verbosity="warn",
        )

    packed = PackedFaces(model)
    inference = packed.infer.get_concrete_function()
    converter = tf.lite.TFLiteConverter.from_concrete_functions([inference], packed)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = calibration
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = converter.inference_output_type = tf.int8

    data = converter.convert()
    interpreter = tf.lite.Interpreter(model_content=data)
    input_quant = interpreter.get_input_details()[0]["quantization"]
    output_quant = interpreter.get_output_details()[0]["quantization"]
    # Keep the embedded decoder's affine constants in sync with the artifact.
    if input_quant != (1.0, -128) or output_quant != (0.020428137853741646, -67):
        raise ValueError(f"Update face.rs for quantization {input_quant=} {output_quant=}")
    args.output.write_bytes(data)


if __name__ == "__main__":
    main()
