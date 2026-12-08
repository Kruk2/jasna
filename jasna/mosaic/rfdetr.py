from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

logger = logging.getLogger(__name__)

from jasna.accelerator import cuda_arch_name, current_stream, is_amd_device, is_nvidia_device, new_stream, stream_context, tensorrt_supported
from jasna.engine_paths import get_onnx_tensorrt_engine_path
from jasna.media.resize_normalize import ResizeNormalizer
from jasna.mosaic.detections import Detections
from jasna.tensor_utils import pad_batch_with_last


_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


def compile_rfdetr_engine(
    weights_path: Path,
    device: torch.device,
    *,
    batch_size: int,
    dynamic_batch: bool,
    fp16: bool,
) -> Path:
    from jasna.trt import compile_onnx_to_tensorrt_engine
    return compile_onnx_to_tensorrt_engine(
        weights_path,
        device,
        batch_size=int(batch_size),
        fp16=bool(fp16),
        workspace_gb=20,
        dynamic_batch=dynamic_batch,
    )


class RfDetrMosaicDetectionModel:
    DEFAULT_SCORE_THRESHOLD = 0.25
    MAX_SELECT = 16

    def __init__(
        self,
        *,
        weights_path: Path,
        batch_size: int,
        device: torch.device,
        resolution: int,
        dynamic_batch: bool,
        torch_variant: str | None = None,
        score_threshold: float = DEFAULT_SCORE_THRESHOLD,
        fp16: bool = True,
    ) -> None:
        self.weights_path = weights_path
        self.batch_size = int(batch_size)
        self.device = device
        self.resolution = int(resolution)
        self.dynamic_batch = bool(dynamic_batch)
        self.score_threshold = float(score_threshold)
        self._normalization_cache: dict[
            tuple[torch.device, torch.dtype], tuple[torch.Tensor, torch.Tensor]
        ] = {}
        if self.batch_size <= 0:
            raise ValueError(f"batch_size must be > 0, got {batch_size}")

        if is_amd_device(self.device) or (
            is_nvidia_device(self.device) and not tensorrt_supported()
        ):
            # NVIDIA devices without usable TensorRT (e.g. Windows ARM64,
            # NVIDIA/TensorRT#4904) run the same eager torch model as AMD.
            if torch_variant is None:
                raise RuntimeError(
                    f"RF-DETR requires a torch variant for {weights_path.name} on this device"
                )
            from jasna.mosaic.rfdetr_torch_runner import RfDetrTorchRunner

            self.runner = RfDetrTorchRunner(
                self.weights_path,
                input_shapes=[
                    (self.batch_size, 3, self.resolution, self.resolution)
                ],
                device=self.device,
                fp16=bool(fp16),
                resolution=self.resolution,
                variant=torch_variant,
            )
            self.engine_path = self.weights_path
            self._stream = None if is_nvidia_device(self.device) else new_stream(self.device)
        elif is_nvidia_device(self.device):
            from jasna.trt import require_engine_file
            from jasna.trt.trt_runner import TrtRunner

            self.engine_path = get_onnx_tensorrt_engine_path(
                self.weights_path, gpu=cuda_arch_name(self.device), batch_size=self.batch_size, fp16=bool(fp16),
                dynamic_batch=self.dynamic_batch,
            )
            self.runner = TrtRunner(
                require_engine_file(self.engine_path),
                input_shapes=[
                    (self.batch_size, 3, self.resolution, self.resolution)
                ],
                device=self.device,
            )
            self._stream = None
        else:
            raise RuntimeError(
                f"RF-DETR is not supported on device backend {self.device.type!r}"
            )
        self._input_name = self.runner.input_names[0]
        self.input_dtype = self.runner.input_dtypes[self._input_name]
        resizer = ResizeNormalizer(
            device=self.device,
            dtype=self.input_dtype,
            mean=_IMAGENET_MEAN,
            std=_IMAGENET_STD,
            fill=(0.0, 0.0, 0.0),
        )
        self._resizer = resizer if resizer.available else None

        self.boxes_out = next(
            name
            for name in self.runner.output_names
            if self.runner.outputs[name].ndim == 3
            and (
                self.runner.outputs[name].shape[-1] == 4
                or name.lower() == "dets"
                or "box" in name.lower()
            )
        )
        self.masks_out = next(k for k in self.runner.output_names if self.runner.outputs[k].ndim == 4)
        self.logits_out = next(k for k in self.runner.output_names if k not in {self.boxes_out, self.masks_out})
        logger.info("RF-DETR detection model loaded: %s (batch_size=%d)", self.engine_path, self.batch_size)

    def close(self) -> None:
        if self.runner is not None:
            self.runner.close()
            self.runner = None

    def _normalization(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        key = (x.device, x.dtype)
        cached = self._normalization_cache.get(key)
        if cached is None:
            mean = x.new_tensor(_IMAGENET_MEAN)[:, None, None]
            std = x.new_tensor(_IMAGENET_STD)[:, None, None]
            cached = (mean, std)
            self._normalization_cache[key] = cached
        return cached

    def _preprocess(self, frames_uint8_bchw: torch.Tensor) -> torch.Tensor:
        if self._resizer is not None and frames_uint8_bchw.dtype is torch.uint8:
            return self._resizer.run(
                frames_uint8_bchw,
                out_hw=(self.resolution, self.resolution),
                content=(0, 0, self.resolution, self.resolution),
            )
        x = frames_uint8_bchw.to(device=self.device, dtype=self.input_dtype).div_(255.0)
        x = F.interpolate(x, size=(self.resolution, self.resolution), mode="bilinear", align_corners=False)
        mean, std = self._normalization(x)
        return (x - mean) / std

    def _infer(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        # Short batches are padded too: AMD's MIOpen tuning holds only the full batch size.
        if x.shape[0] == self.batch_size:
            return self.runner.infer({self._input_name: x})

        output_parts: dict[str, list[torch.Tensor]] = {
            name: [] for name in self.runner.output_names
        }
        for chunk in x.split(self.batch_size):
            effective_batch_size = int(chunk.shape[0])
            padded = pad_batch_with_last(chunk, batch_size=self.batch_size)
            outputs = self.runner.infer({self._input_name: padded})
            for name in output_parts:
                output_parts[name].append(
                    outputs[name][:effective_batch_size].clone()
                )
        return {
            name: torch.cat(parts, dim=0)
            for name, parts in output_parts.items()
        }

    @staticmethod
    def _postprocess(
        *,
        pred_boxes: torch.Tensor,  # (B, Q, 4) cxcywh normalized
        pred_logits: torch.Tensor,  # (B, Q, C)
        pred_masks: torch.Tensor,  # (B, Q, Hm, Wm)
        target_hw: tuple[int, int],
        score_threshold: float,
        max_select: int,
    ) -> tuple[list[np.ndarray], list[torch.Tensor]]:
        b, q, c = pred_logits.shape
        prob = pred_logits.sigmoid()
        k = min(max_select, q)
        topk_values, topk_indexes = torch.topk(prob.view(b, -1), k, dim=1)
        topk_boxes = topk_indexes // c

        th, tw = target_hw
        x_c, y_c, w, h = pred_boxes.unbind(-1)
        boxes = torch.stack(
            ((x_c - 0.5 * w) * tw, (y_c - 0.5 * h) * th, (x_c + 0.5 * w) * tw, (y_c + 0.5 * h) * th), dim=-1
        )
        boxes = boxes.gather(1, topk_boxes.unsqueeze(-1).expand(b, k, 4))

        hm, wm = pred_masks.shape[-2], pred_masks.shape[-1]
        masks = pred_masks.gather(1, topk_boxes[:, :, None, None].expand(b, k, hm, wm)) > 0.0

        # topk is sorted, so each frame's detections above the threshold are a prefix of its K.
        counts = (topk_values > score_threshold).sum(1)
        boxes_and_counts = torch.cat((boxes.float().reshape(b, k * 4), counts[:, None].float()), 1).cpu().numpy()
        boxes_cpu = boxes_and_counts[:, :-1].reshape(b, k, 4)
        counts_cpu = boxes_and_counts[:, -1].astype(np.int64)

        boxes_list = []
        masks_list = []
        for i in range(b):
            frame_boxes = boxes_cpu[i, : counts_cpu[i]]
            # RF-DETR sometimes scores an empty box such as [0, 0, 0, 0] above the threshold.
            keep = np.flatnonzero((frame_boxes[:, 2] > frame_boxes[:, 0]) & (frame_boxes[:, 3] > frame_boxes[:, 1]))
            if keep.size == len(frame_boxes):
                boxes_list.append(frame_boxes)
                masks_list.append(masks[i, : counts_cpu[i]].clone())
            else:
                boxes_list.append(frame_boxes[keep])
                masks_list.append(masks[i, keep.tolist()])
        return boxes_list, masks_list

    def scan_scores_masks(
        self, frames_uint8_bchw: torch.Tensor, *, mask_hw: tuple[int, int]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """GPU-only fast path for whole-video scanning: per-frame best score
        (B,) float32 and merged low-res mask (B, mask_h, mask_w) bool, with no
        host synchronization."""

        x = self._preprocess(frames_uint8_bchw)
        outs = self._infer(x)
        per_query = outs[self.logits_out].sigmoid().amax(dim=-1)  # (B, Q)
        scores = per_query.amax(dim=-1).float()  # (B,)
        pred_masks = outs[self.masks_out]  # (B, Q, Hm, Wm)
        active = (pred_masks > 0.0) & (per_query > self.score_threshold)[:, :, None, None]
        merged = active.any(dim=1, keepdim=True).float()
        merged = F.interpolate(merged, size=mask_hw, mode="area") > 0.0
        return scores, merged[:, 0]

    def __call__(self, frames_uint8_bchw: torch.Tensor, *, target_hw: tuple[int, int]) -> Detections:
        if self._stream is None:
            return self._detect(frames_uint8_bchw, target_hw)
        return self._detect_on_own_stream(frames_uint8_bchw, target_hw)

    def _detect_on_own_stream(self, frames_uint8_bchw: torch.Tensor, target_hw: tuple[int, int]) -> Detections:
        """Detect on the model's stream, so the pipeline's restore and blend work on the
        caller's stream does not queue between the detector's kernels.

        The model stream first waits for the caller's work (the frames' writers). Every
        intermediate is allocated and freed on it, so the allocator reuses them in stream
        order. ``_postprocess`` copies to the host on it, which returns only after every
        read of the frames, so the frames need no ``record_stream``. Only the masks leave:
        the caller's stream waits for them, and each is recorded on it so its block is not
        handed back to the model stream while the caller's queued work still reads it
        (issue #252).
        """
        caller = current_stream(self.device)
        self._stream.wait_stream(caller)
        with stream_context(self._stream):
            detections = self._detect(frames_uint8_bchw, target_hw)
        caller.wait_stream(self._stream)
        for masks in detections.masks:
            masks.record_stream(caller)
        return detections

    def _detect(self, frames_uint8_bchw: torch.Tensor, target_hw: tuple[int, int]) -> Detections:
        x = self._preprocess(frames_uint8_bchw)
        outs = self._infer(x)
        boxes_list, masks_list = self._postprocess(
            pred_boxes=outs[self.boxes_out],
            pred_logits=outs[self.logits_out],
            pred_masks=outs[self.masks_out],
            target_hw=target_hw,
            score_threshold=self.score_threshold,
            max_select=self.MAX_SELECT,
        )
        return Detections(
            boxes_xyxy=boxes_list,
            masks=masks_list,
        )
