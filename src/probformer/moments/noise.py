import hashlib
import torch


def auxiliary_seed(seed, step, inner, kind, index=0):
    key = f"sd3-image-v1:{seed}:{step}:{inner}:{kind}:{index}"
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big") % (2**63 - 1)


def sample_noise(reference, seed):
    # Separate CPU generator: candidate count never changes native sampling RNG.
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randn(reference.shape, generator=generator, dtype=torch.float32).to(
        device=reference.device, dtype=reference.dtype
    )
