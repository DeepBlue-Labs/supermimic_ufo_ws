"""Load the calibrated actor and evaluate candidates sharing one feature extractor."""

from __future__ import annotations

from types import SimpleNamespace

import torch
from tensordict import TensorDict

from supermimic.models import MultiEncoderAE


def load_actor(path, device):
  actor = MultiEncoderAE(
    obs_dim=93,
    action_dim=29,
    # Only slot names and widths are needed. Avoid importing MJLab in the deployment simulator.
    task_specs=[
      SimpleNamespace(name="motion", goal_dim=640),
      SimpleNamespace(name="velocity", goal_dim=3),
    ],
    slot_mix={"motion": 1.0, "velocity": 0.0},
    latent_dim=32,
    hidden_dims=(2048, 1024, 512, 256),
    latent_bc_weight=0.1,
    history_length=4,
  )
  state = torch.load(path, map_location="cpu", weights_only=True)
  actor.load_state_dict(state, strict=True)
  if not all(torch.isfinite(v).all() for v in actor.state_dict().values()):
    raise ValueError("Nonfinite input policy")
  return actor.to(device).eval().requires_grad_(False)


class Population:
  """Share the trained feature extractor and vary only the decoder's output weights."""

  def __init__(self, actor, device):
    self.actor = actor
    self.device = device
    self.body = actor.decoder[:-1]
    self.head = actor.decoder[-1]
    self.key = "decoder." + str(len(actor.decoder) - 1) + ".weight"
    self.features = []
    self.basis = None
    self.weights = None

  def set_weights(self, x):
    self.weights = (
      self.head.weight[None, :, :] + torch.as_tensor(x, device=self.device) @ self.basis
    )

  def __call__(self, h, g, frame):
    h = torch.from_numpy(h).to(self.device)
    g = torch.from_numpy(g).to(self.device)
    a = self.actor
    z = torch.tanh(a.encoders.motion(a.goal_normalizers.motion(g)))
    features = self.body(torch.cat([z, a.obs_normalizer(h).flatten(1)], dim=1))
    if self.weights is None:
      self.features.append(features)
      y = self.head(features)
      if frame in (0, 73, 77, 150):
        expected = a(TensorDict(dict(history=h, goal_motion=g), batch_size=[len(g)]))
        torch.testing.assert_close(y, expected, rtol=2e-5, atol=2e-5)
    else:
      batch = features.reshape(len(self.weights), -1, features.shape[1])
      y = torch.bmm(batch, self.weights.transpose(1, 2)).flatten(0, 1) + self.head.bias
    return y.cpu().numpy()

  def checkpoint(self):
    if self.weights is None or len(self.weights) != 1:
      raise RuntimeError("Single candidate expected")
    state = self.actor.state_dict()
    state[self.key] = self.weights[0].contiguous().clone()
    return state
