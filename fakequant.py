# QAT for MLP with signed activations (int8 range) and 5-bit weights
# - Activations: per-tensor signed [-128, 127]
# - Weights: per-channel symmetric [-16, 15] (int5-range), still stored as qint8
# - We DO NOT lower to backend int8 kernels (which require quint8 activations).
# - We export FP32 ONNX and dump learned scales/zero-points for later ONNX QDQ.

import os
import time
from dataclasses import dataclass
from typing import Tuple, Dict, Any

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from tqdm import tqdm

# torchvision for MNIST
import torchvision
import torchvision.transforms as T

# ---- Quantization (FX) imports ----
from torch.ao.quantization.quantize_fx import prepare_qat_fx, convert_fx
from torch.ao.quantization import QConfig, QConfigMapping
from torch.ao.quantization.fake_quantize import FakeQuantize
from torch.ao.quantization.observer import (
    MovingAverageMinMaxObserver,   # QAT-friendly for activations
    PerChannelMinMaxObserver       # per-channel for weights
)
# from torch.ao.quantization.backend_config import get_default_backend_config

# --------------- Configs ---------------

SEED = 1337
torch.manual_seed(SEED)

@dataclass
class TrainConfig:
    epochs: int = 5
    lr: float = 1e-3
    batch_size: int = 256
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

# --------------- Model ---------------

class MultilayerPerceptron(nn.Module):
    def __init__(self, in_features=784, out_features=10):
        super().__init__()
        self.fc1 = nn.Linear(in_features, 120, bias=True)
        self.fc2 = nn.Linear(120, 84, bias=True)
        self.fc3 = nn.Linear(84, out_features, bias=True)

    def forward(self, x):
        # x is [N, 784] already (we'll flatten in the transform)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return F.log_softmax(x, dim=1)

# --------------- QConfig Helpers ---------------

def get_qconfig_5w_8a() -> QConfig:
    """
    - Activations: signed int8, per-tensor, range [-128, 127]
      Use MovingAverageMinMaxObserver for QAT stability.
    - Weights: signed "int5" range [-16, 15], per-channel symmetric
      (still stored as qint8 but clamped by quant_min/max).
    """
    act_obs = MovingAverageMinMaxObserver.with_args(
        dtype=torch.qint8,
        qscheme=torch.per_tensor_affine,  # affine works fine; zp may converge near 0 for symmetric
        quant_min=-128,
        quant_max=127,
        averaging_constant=0.01,
    )
    wt_obs = PerChannelMinMaxObserver.with_args(
        dtype=torch.qint8,
        qscheme=torch.per_channel_symmetric,
        quant_min=-16,
        quant_max=15,
        ch_axis=0,  # out_features dimension for Linear
    )
    return QConfig(
        activation=FakeQuantize.with_args(observer=act_obs),
        weight=FakeQuantize.with_args(observer=wt_obs),
    )

# --------------- Data ---------------

def get_mnist_loaders(batch_size: int) -> Tuple[torch.utils.data.DataLoader, torch.utils.data.DataLoader]:
    transform = T.Compose([
        T.ToTensor(),
        T.Normalize((0.1307,), (0.3081,)),  # standard MNIST normalization
        T.Lambda(lambda x: x.view(-1)),     # flatten 28x28 => 784
    ])
    train_set = torchvision.datasets.MNIST(
        root="data", train=True, download=True, transform=transform
    )
    test_set = torchvision.datasets.MNIST(
        root="data", train=False, download=True, transform=transform
    )
    train_loader = torch.utils.data.DataLoader(
        train_set, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True
    )
    test_loader = torch.utils.data.DataLoader(
        test_set, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True
    )
    return train_loader, test_loader

# --------------- Train / Eval ---------------

def train_one_epoch(model: nn.Module, loader, criterion, optimizer, device, epoch: int):
    model.train()
    running_loss, correct, total = 0.0, 0, 0
    pbar = tqdm(loader, desc=f"Epoch {epoch} [Train]", leave=False, ncols=100)
    for inputs, targets in pbar:
        inputs, targets = inputs.to(device, non_blocking=True), targets.to(device, non_blocking=True)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * inputs.size(0)
        pred = outputs.argmax(dim=1)
        total += targets.size(0)
        correct += (pred == targets).sum().item()

        pbar.set_postfix(loss=f"{running_loss/total:.4f}", acc=f"{100.0*correct/total:.2f}%")
    return running_loss/total, 100.0*correct/total

@torch.no_grad()
def evaluate(model: nn.Module, loader, criterion, device, tag: str):
    model.eval()
    running_loss, correct, total = 0.0, 0, 0
    pbar = tqdm(loader, desc=f"[Eval:{tag}]", leave=False, ncols=100)
    for inputs, targets in pbar:
        inputs, targets = inputs.to(device, non_blocking=True), targets.to(device, non_blocking=True)
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        running_loss += loss.item() * inputs.size(0)
        pred = outputs.argmax(dim=1)
        total += targets.size(0)
        correct += (pred == targets).sum().item()
        pbar.set_postfix(loss=f"{running_loss/total:.4f}", acc=f"{100.0*correct/total:.2f}%")
    return running_loss/total, 100.0*correct/total

# --------------- QAT Prep / Freeze ---------------

def prepare_qat(model: nn.Module, example_inputs: Tuple[torch.Tensor, ...]) -> nn.Module:
    """
    Insert observers and fake-quant modules using FX QAT.
    We do NOT pass a backend_config because we are not lowering to FBGEMM/QNNPACK.
    """
    qconfig = get_qconfig_5w_8a()
    mapping = QConfigMapping().set_global(qconfig)
    prepared = prepare_qat_fx(model, mapping, example_inputs=example_inputs)  # inserts obs + fakequant
    return prepared

def freeze_qat_observers(model: nn.Module):
    """
    Stop updating min/max in observers before final fine-tune/eval.
    Keep fake-quant active.
    """
    for m in model.modules():
        if isinstance(m, FakeQuantize):
            m.disable_observer()
            m.enable_fake_quant()

# --------------- Collect QAT params (for ONNX QDQ later) ---------------

def collect_qat_scales(model: nn.Module) -> Dict[str, Dict[str, Any]]:
    """
    Walk FakeQuantize modules and read their learned scales/zero_points
    so you can drive ONNX Runtime static quantization with *your* QAT ranges.
    Returns a dict: {module_name: {"scale": tensor, "zero_point": tensor, "quant_min": int, "quant_max": int}}
    """
    out = {}
    for name, m in model.named_modules():
        if isinstance(m, FakeQuantize):
            entry = {
                "scale": m.scale.detach().cpu().clone(),
                "zero_point": m.zero_point.detach().cpu().clone(),
                "quant_min": m.quant_min,
                "quant_max": m.quant_max,
                "dtype": str(m.dtype),
                "qscheme": str(m.qscheme),
            }
            out[name] = entry
    return out

import json
import onnx
import numpy as np
from typing import Iterator, Dict, List, Any
from onnxruntime.quantization import (
    quantize_static,
    CalibrationDataReader,
    QuantType,
    QuantFormat,
    CalibrationMethod,
)

class MNISTCalibReader(CalibrationDataReader):
    """
    Simple calibration reader for ONNXRuntime static quantization.
    Feeds a few MNIST batches (already flattened to [N,784]) to compute activation scales.
    """
    def __init__(self, dataloader, input_name: str = "input", num_batches: int = 50, device="cpu"):
        self.enum_data = None
        self.input_name = input_name
        self.device = device
        self._cache: List[Dict[str, np.ndarray]] = []

        count = 0
        for x, _ in dataloader:
            x = x.to("cpu").numpy()  # ORT expects numpy
            self._cache.append({self.input_name: x})
            count += 1
            if count >= num_batches:
                break

    def get_next(self) -> Dict[str, np.ndarray] | None:
        if self.enum_data is None:
            self.enum_data = iter(self._cache)
        return next(self.enum_data, None)

def build_weight_overrides_from_qat(qat_model: nn.Module) -> Dict[str, List[Dict[str, Any]]]:
    """
    Produce ORT 'TensorQuantOverrides' for Linear weights from QAT fake-quant modules.
    Keys should match ONNX initializer names (PyTorch usually exports as 'fcX.weight').
    Values: list of dicts (per-channel) with 'axis', 'scale', 'zero_point'.
    """
    overrides: Dict[str, List[Dict[str, Any]]] = {}

    # Try to find modules with a 'weight_fake_quant' attr (common in FX QAT prepare)
    for name, mod in qat_model.named_modules():
        fq = getattr(mod, "weight_fake_quant", None)
        if isinstance(fq, FakeQuantize):
            # If per-channel: scale is 1D [out_features]
            scale_t = fq.scale.detach().cpu().flatten()
            zp_t = fq.zero_point.detach().cpu().flatten()
            if scale_t.numel() > 1:
                # Per-channel (axis=0 for Linear weights)
                entry = [{"axis": 0, "scale": float(scale_t[i]), "zero_point": int(zp_t[i])}
                         for i in range(scale_t.numel())]
            else:
                # Per-tensor
                entry = [{"scale": float(scale_t.item()), "zero_point": int(zp_t.item())}]

            # Map prepared module name to ONNX initializer name: assume "<name>.weight"
            onnx_weight_name = f"{name}.weight"
            overrides[onnx_weight_name] = entry

    return overrides

def quantize_onnx_with_qat(onnx_in: str,
                           onnx_out: str,
                           qat_model_for_scales: nn.Module,
                           calib_loader,
                           signed_activations: bool = True):
    """
    Quantize FP32 ONNX -> INT8 QDQ using ORT.
    - Reuse QAT-learned weight scales via TensorQuantOverrides.
    - Calibrate activations (optionally symmetric signed INT8).
    """
    # 1) Build tensor-level overrides for weights from QAT model
    tensor_quant_overrides = build_weight_overrides_from_qat(qat_model_for_scales)

    # 2) Create a calibration reader over a few batches
    calib_reader = MNISTCalibReader(calib_loader, input_name="input", num_batches=50)

    # 3) Run ORT static QDQ quantization
    extra_options = {
        # Enforce our tensor-specific params:
        "TensorQuantOverrides": tensor_quant_overrides,
        # Keep removable activations if you need strict Q/DQ visibility (optional):
        "QDQKeepRemovableActivations": False,
        "ActivationSymmetric": signed_activations,  # deprecated, use QuantType.QInt8
    }

    quantize_static(
        model_input=onnx_in,
        model_output=onnx_out,
        calibration_data_reader=calib_reader,
        # QDQ inserts QuantizeLinear/DequantizeLinear ops:
        quant_format=QuantFormat.QOperator,
        # Use signed INT8 for activations to match your QAT intent
        activation_type=QuantType.QInt8 if signed_activations else QuantType.QUInt8,
        weight_type=QuantType.QInt8,   # weights signed (per-channel)
        calibrate_method=CalibrationMethod.MinMax,
        per_channel=True,              # let ORT emit per-channel QDQ where supported
        reduce_range=False,
        extra_options=extra_options,
    )

    print(f"[ORT] Quantized ONNX (QDQ) written to: {onnx_out}")


# --------------- Main ---------------

def main(cfg: TrainConfig):
    print(f"Device: {cfg.device}")
    device = torch.device(cfg.device)

    # Data
    train_loader, test_loader = get_mnist_loaders(cfg.batch_size)

    # Float model (optional pretrain)
    float_model = MultilayerPerceptron().to(device)
    torch.backends.cudnn.benchmark = True if device.type == "cuda" else False

    # Prepare for QAT
    example = (torch.randn(1, 784).to(device),)
    qat_model = prepare_qat(float_model, example)
    qat_model.to(device)

    # Train (QAT)
    criterion = nn.NLLLoss()
    optimizer = optim.Adam(qat_model.parameters(), lr=cfg.lr)

    best_acc = 0.0
    t0 = time.time()
    for epoch in range(1, cfg.epochs + 1):
        tr_loss, tr_acc = train_one_epoch(qat_model, train_loader, criterion, optimizer, device, epoch)
        te_loss, te_acc = evaluate(qat_model, test_loader, criterion, device, f"epoch{epoch}")
        print(f"Epoch {epoch:02d} | train {tr_loss:.4f}/{tr_acc:5.2f}% | test {te_loss:.4f}/{te_acc:5.2f}%")
        best_acc = max(best_acc, te_acc)

        # (Optional) You can freeze observers in the last 1–2 epochs for stability
        if epoch == cfg.epochs - 1:
            freeze_qat_observers(qat_model)

    print(f"Training done in {time.time()-t0:.1f}s, best test acc ~{best_acc:.2f}%")

    # Save QAT (prepared) state dict
    os.makedirs("artifacts", exist_ok=True)
    torch.save(qat_model.state_dict(), "artifacts/mlp_qat_prepared.pth")

    # Keep a *reference* quantized model (Q/DQ), do NOT lower to FBGEMM/QNNPACK kernels.
    # This keeps your qint8 activations legal inside PyTorch:
    # ref_qdq = convert_fx(qat_model.eval(), backend_config=get_default_backend_config("none"))
    # torch.save(ref_qdq.state_dict(), "artifacts/mlp_qdq_reference.pth")

    # # Quick eval (still FP math with Q/DQ)
    # te_loss_ref, te_acc_ref = evaluate(ref_qdq, test_loader, criterion, device, "ref_qdq")
    # print(f"[Reference Q/DQ] test {te_loss_ref:.4f}/{te_acc_ref:5.2f}%")

    # Export FP32 ONNX (robust path). ONNX QDQ export from PyTorch can be fragile.
    # Later: quantize the ONNX with ORT using the scales/ZPs learned here.
    dummy = torch.randn(1, 784).to(device)
    fp32_export_model = MultilayerPerceptron().to(device)
    fp32_export_model.load_state_dict(float_model.state_dict())  # same structure as QAT base

    torch.onnx.export(
        fp32_export_model.eval(), dummy, "artifacts/mlp_float.onnx",
        export_params=True, opset_version=13,
        input_names=["input"], output_names=["output"],
        dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}}
    )
    print("Saved FP32 ONNX to artifacts/mlp_float.onnx")

    # Dump QAT-learned scales/zps (from the prepared QAT graph) for ORT static QDQ
    import json
    qat_scales = collect_qat_scales(qat_model.cpu())
    with open("artifacts/qat_scales.json", "w") as f:
        json.dump(
            {k: {kk: (vv.tolist() if torch.is_tensor(vv) else vv) for kk, vv in d.items()}
             for k, d in qat_scales.items()},
            f, indent=2
        )
    print("Saved QAT scales/zps to artifacts/qat_scales.json")
    calib_train_loader, _ = get_mnist_loaders(batch_size=128)
    onnx_in = "artifacts/mlp_float.onnx"
    onnx_out = "artifacts/mlp_qop_int8.onnx"

    # IMPORTANT: pass the *trained* QAT model (with frozen observers) so weight scales are final
    quantize_onnx_with_qat(
        onnx_in=onnx_in,
        onnx_out=onnx_out,
        qat_model_for_scales=qat_model.cpu().eval(),
        calib_loader=calib_train_loader,
        signed_activations=True,  # keep activations signed (qint8)
    )

if __name__ == "__main__":
    cfg = TrainConfig()
    main(cfg)
