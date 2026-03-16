import numpy as np
import torch

from app.model.constants import MAX_FRAMES, NUM_LANDMARKS, NUM_COORDS


def prepare_input(
    frames_list: list[np.ndarray],
    device: torch.device,
    min_frames: int = 5,
) -> tuple[torch.Tensor, torch.Tensor] | tuple[None, None]:
    """Convert a list of (92, 3) landmark arrays to model-ready tensors.

    Downsamples to MAX_FRAMES if needed, pads if shorter.
    Returns (frames_tensor, non_empty_idxs_tensor) or (None, None).
    """
    n = len(frames_list)
    if n < min_frames:
        return None, None

    if n > MAX_FRAMES:
        indices = np.linspace(0, n - 1, MAX_FRAMES, dtype=int)
        frames_list = [frames_list[i] for i in indices]
        n = MAX_FRAMES

    arr = np.stack(frames_list, axis=0).astype(np.float32)

    if n < MAX_FRAMES:
        pad = np.zeros((MAX_FRAMES - n, NUM_LANDMARKS, NUM_COORDS), dtype=np.float32)
        arr = np.concatenate([arr, pad], axis=0)

    non_empty = np.any(arr != 0, axis=(1, 2))
    ne_idxs = np.where(non_empty, np.arange(MAX_FRAMES, dtype=np.float32), -1.0)

    frames_t = torch.from_numpy(arr).unsqueeze(0).to(device)
    idxs_t = torch.from_numpy(ne_idxs).unsqueeze(0).to(device)
    return frames_t, idxs_t


def run_inference(
    model: torch.nn.Module,
    frames_list: list[np.ndarray],
    device: torch.device,
    min_frames: int = 5,
) -> np.ndarray | None:
    """Run model inference on a sequence of landmark frames.

    Returns softmax probability array of shape (num_classes,) or None.
    """
    ft, it = prepare_input(frames_list, device, min_frames)
    if ft is None:
        return None

    with torch.no_grad():
        if device.type == "cuda":
            with torch.amp.autocast("cuda"):
                logits = model(ft, it)
        else:
            logits = model(ft, it)
        return torch.softmax(logits, dim=1)[0].cpu().numpy()
