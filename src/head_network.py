"""A small, single-class CenterNet-style head localizer; no helmet logits, no CV2.

The ImageNet backbone comes from torchvision. The neck, targets, losses and
decoding are implemented here. This is not an official CenterNet reproduction.
"""

import math
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights

VERSION = "MNV3_SMALL_CENTER_HEAD_V1"
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def letterbox(image, side=384):
    image = image.convert("RGB")
    ratio = min(side / image.width, side / image.height)
    width, height = max(1, round(image.width * ratio)), max(1, round(image.height * ratio))
    left, top = (side - width) // 2, (side - height) // 2
    canvas = Image.new("RGB", (side, side), (124, 116, 104))
    canvas.paste(image.resize((width, height), Image.Resampling.BILINEAR), (left, top))
    array = np.array(canvas, dtype=np.float32).transpose(2, 0, 1) / 255
    tensor = (torch.from_numpy(array) - MEAN) / STD
    # Rounded resize can have distinct x/y scale factors.
    return tensor, (width / image.width, height / image.height, left, top)


class Refine(nn.Sequential):
    def __init__(self, width):
        super().__init__(
            nn.Conv2d(width, width, 3, padding=1, groups=width, bias=False),
            nn.GroupNorm(4, width),
            nn.ReLU(inplace=True),
            nn.Conv2d(width, width, 1, bias=False),
            nn.GroupNorm(4, width),
            nn.ReLU(inplace=True),
        )


class HeadNeck(nn.Module):
    def __init__(self, width=32):
        super().__init__()
        self.lateral = nn.ModuleList(nn.Conv2d(c, width, 1) for c in [16, 24, 48, 576])
        self.refine = nn.ModuleList(Refine(width) for _ in range(4))
        self.shared = Refine(width)
        self.heat = nn.Conv2d(width, 1, 1)
        self.box = nn.Conv2d(width, 4, 1)
        nn.init.constant_(self.heat.bias, -2.19)
        nn.init.zeros_(self.box.weight)
        with torch.no_grad():
            self.box.bias.copy_(torch.tensor([math.log(8.0), math.log(8.0), 0.0, 0.0]))

    def forward(self, features):
        x = self.refine[-1](self.lateral[-1](features[-1]))
        for i in [2, 1, 0]:
            x = F.interpolate(x, size=features[i].shape[-2:], mode="nearest")
            x = self.refine[i](x + self.lateral[i](features[i]))
        x = self.shared(x)
        return self.heat(x), self.box(x)


class HeadLocalizer(nn.Module):
    def __init__(self, pretrained=False):
        super().__init__()
        weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = mobilenet_v3_small(weights=weights).features
        self.neck = HeadNeck()
        self.backbone.requires_grad_(False)
        self.backbone.eval()

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        return self

    def features(self, image):
        result = []
        for index, layer in enumerate(self.backbone):
            image = layer(image)
            if index in [1, 3, 8, 12]:
                # Match the float16 training cache.
                result.append(image.to(torch.float16).float())
        return result

    def forward(self, image):
        return self.neck(self.features(image))


def gaussian_radius(height, width, overlap=0.7):
    b1 = height + width
    c1 = width * height * (1 - overlap) / (1 + overlap)
    r1 = (b1 + math.sqrt(max(0.0, b1 * b1 - 4 * c1))) / 2
    b2 = 2 * (height + width)
    c2 = (1 - overlap) * width * height
    r2 = (b2 + math.sqrt(max(0.0, b2 * b2 - 16 * c2))) / 2
    b3 = -2 * overlap * (height + width)
    c3 = (overlap - 1) * width * height
    r3 = (b3 + math.sqrt(max(0.0, b3 * b3 - 16 * overlap * c3))) / 2
    return max(0, int(min(r1, r2, r3)))


def targets(boxes, transform, side=384):
    grid = side // 4
    heat = np.zeros((1, grid, grid), np.float32)
    regression = np.zeros((4, grid, grid), np.float32)
    mask = np.zeros((1, grid, grid), np.float32)
    sx, sy, left, top = transform
    for x, y, w, h in boxes:
        if w <= 0 or h <= 0:
            raise ValueError("Invalid training box")
        cx, cy = ((x + w / 2) * sx + left) / 4, ((y + h / 2) * sy + top) / 4
        ix, iy = min(grid - 1, max(0, int(cx))), min(grid - 1, max(0, int(cy)))
        gw, gh = max(w * sx / 4, 0.05), max(h * sy / 4, 0.05)
        radius = min(grid // 2, gaussian_radius(gh, gw))
        axis = np.arange(-radius, radius + 1, dtype=np.float32)
        gaussian = np.exp(
            -(axis[:, None] ** 2 + axis[None, :] ** 2) / (2 * ((2 * radius + 1) / 6) ** 2)
        )
        l, r, t, b = (
            min(ix, radius),
            min(grid - ix - 1, radius),
            min(iy, radius),
            min(grid - iy - 1, radius),
        )
        view = heat[0, iy - t : iy + b + 1, ix - l : ix + r + 1]
        np.maximum(
            view, gaussian[radius - t : radius + b + 1, radius - l : radius + r + 1], out=view
        )
        regression[:, iy, ix] = [math.log(gw), math.log(gh), cx - ix, cy - iy]
        mask[0, iy, ix] = 1
    return heat, regression, mask


def loss(output, truth):
    heat_logits, regression = output
    heat, target_box, mask = truth
    positive = heat.eq(1)
    negative_weight = (1 - heat).pow(4)
    probability = heat_logits.sigmoid()
    focal_positive = -F.logsigmoid(heat_logits) * (1 - probability).pow(2) * positive
    focal_negative = (
        -F.logsigmoid(-heat_logits) * probability.pow(2) * negative_weight * (~positive)
    )
    count = mask.sum().clamp_min(1)
    focal = (focal_positive.sum() + focal_negative.sum()) / count
    wh = (
        F.smooth_l1_loss(regression[:, :2], target_box[:, :2], reduction="none") * mask
    ).sum() / count
    offset = (
        F.l1_loss(regression[:, 2:].sigmoid(), target_box[:, 2:], reduction="none") * mask
    ).sum() / count
    total = focal + wh + offset
    return total, {
        "heat": float(focal.detach()),
        "wh": float(wh.detach()),
        "offset": float(offset.detach()),
    }


def nms(rows, threshold=0.4):
    """Greedy IoU suppression without an output-count cap."""
    if not rows:
        return []
    boxes = np.asarray([r["box"] for r in rows], dtype=np.float64)
    scores = np.asarray([r["head_score"] for r in rows])
    order = np.argsort(-scores, kind="stable")
    end = boxes[:, :2] + boxes[:, 2:]
    area = boxes[:, 2] * boxes[:, 3]
    keep = []
    while order.size:
        i = int(order[0])
        keep.append(rows[i])
        others = order[1:]
        wh = np.maximum(
            0, np.minimum(end[i], end[others]) - np.maximum(boxes[i, :2], boxes[others, :2])
        )
        intersection = wh[:, 0] * wh[:, 1]
        iou = intersection / np.maximum(area[i] + area[others] - intersection, 1e-12)
        order = others[iou <= threshold]
    return keep


def decode(output, transforms, sizes, floor=0.01):
    if not 0 <= floor <= 1:
        raise ValueError("Invalid confidence floor")
    logits, regression = output
    heat = logits.sigmoid()
    peaks = (heat == F.max_pool2d(heat, 3, stride=1, padding=1)) & (heat >= floor)
    results = []
    for index, (transform, size) in enumerate(zip(transforms, sizes)):
        ys, xs = torch.where(peaks[index, 0])
        values = regression[index, :, ys, xs].detach().cpu().numpy()
        scores = heat[index, 0, ys, xs].detach().cpu().numpy()
        xs, ys = xs.cpu().numpy(), ys.cpu().numpy()
        wh = np.exp(np.clip(values[:2], -4, 6)) * 4
        offsets = 1 / (1 + np.exp(-np.clip(values[2:], -30, 30)))
        centers = (np.stack([xs, ys]) + offsets) * 4
        sx, sy, left, top = transform
        start = (centers - wh / 2 - np.array([[left], [top]])) / np.array([[sx], [sy]])
        end = (centers + wh / 2 - np.array([[left], [top]])) / np.array([[sx], [sy]])
        width, height = size
        start = np.clip(start, 0, np.array([[width], [height]]))
        end = np.clip(end, 0, np.array([[width], [height]]))
        rows = []
        for j, score in enumerate(scores):
            bw, bh = end[:, j] - start[:, j]
            if (
                bw >= 1
                and bh >= 1
                and 0 <= (centers[0, j] - left) / sx < width
                and 0 <= (centers[1, j] - top) / sy < height
            ):
                rows.append(
                    {
                        "box": [float(start[0, j]), float(start[1, j]), float(bw), float(bh)],
                        "head_score": float(score),
                        "label": 0,
                        "helmet_score": 0.0,
                    }
                )
        results.append(sorted(rows, key=lambda r: -r["head_score"]))
    return results
