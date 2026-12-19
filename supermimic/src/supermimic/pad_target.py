"""Normal-force targets shared by simulation, training and deployment evaluation."""

import math

N_PER_KGF = 9.80665
DEFAULT_PAD_KGF = 3.0
TOLERANCE = 0.10


def positive_kgf(value):
  kgf = float(value)
  if not 0 < kgf * N_PER_KGF * (1 + TOLERANCE) < math.inf:
    raise ValueError("拳靶目标 --pad-kgf 必须是有限正数。")
  return kgf


def target_band_kgf(kgf):
  """Autonomous hits must reach the requested load without excessive overshoot."""
  return [kgf, kgf + kgf * TOLERANCE]
