import math
import random
import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, SequentialSampler, TensorDataset

from dataset import LanguageModelingDataset
from utils.eval_utils import perplexity
from hyperparams import *
from utils import set_seed


def test_perplexity():
  tokens = torch.tensor([9, 0, 1, 4, 5, 6, 3, 2, 8, 7, 10, 11])
  block_size = 3
  batch_size = 4
  vocab_size = 12

  idx = torch.randn(vocab_size)
  res = torch.zeros(batch_size, block_size, vocab_size)
  res = res + idx # assign the indices to the end

  class DummyModel(nn.Module):
    def __init__(self, vocab_size, block_size) -> None:
      super().__init__()

      self.vocab_size = vocab_size
      self.block_size = block_size
    
    def forward(self, x, y=None):
      [B, T] = x.shape
      return res[0:B, 0:T, :]

  dataset = LanguageModelingDataset(tokens, block_size)
  sampler = SequentialSampler(dataset)
  loader = DataLoader(dataset, batch_size=batch_size, sampler=sampler)

  model = DummyModel(vocab_size, block_size)

  with torch.no_grad():
    total_loss = 0
    total_tokens = 0
    for batch in loader:
      inputs, labels = batch[0].contiguous(), batch[1].contiguous()
      inputs, labels = inputs, labels

      logits = model(inputs, None)  # Forward (Batch, Blocksize, Vocab size)
      B, T, V = logits.shape

      logits = logits.view(B*T, V)
      labels = labels.view(B*T)

      loss = nn.functional.cross_entropy(logits, labels, reduction='sum')

      total_loss += loss.item()
      total_tokens += labels.numel()

  expected_pp = math.exp(total_loss/total_tokens)
  pp = perplexity(model, loader)
  assert math.isclose(expected_pp, pp, rel_tol=1e-6), f"expected_pp: {expected_pp}; pp: {pp}"

def test_deterministic_seeding():
  dataset = TensorDataset(torch.arange(20))

  set_seed(42)
  py_rand_1 = random.random()
  torch_rand_1 = torch.rand(4)
  np_rand_1 = np.random.rand(4)
  gen_1 = torch.Generator().manual_seed(42)
  loader_1 = DataLoader(dataset, batch_size=4, shuffle=True, generator=gen_1)
  batches_1 = [batch[0] for batch in loader_1]
  
  set_seed(42)
  py_rand_2 = random.random()
  torch_rand_2 = torch.rand(4)
  np_rand_2 = np.random.rand(4)
  gen_2 = torch.Generator().manual_seed(42)
  loader_2 = DataLoader(dataset, batch_size=4, shuffle=True, generator=gen_2)
  batches_2 = [batch[0] for batch in loader_2]
  
  assert py_rand_1 == py_rand_2
  assert torch.equal(torch_rand_1, torch_rand_2)
  assert np.allclose(np_rand_1, np_rand_2)
  assert all(torch.equal(b1, b2) for b1, b2 in zip(batches_1, batches_2))

def test_deterministic_dataloading():
  dataset = TensorDataset(torch.arange(20))

  set_seed(42)
  loader_1 = DataLoader(dataset, batch_size=4, shuffle=True)
  batches_1 = [batch[0] for batch in loader_1]
  
  set_seed(42)
  loader_2 = DataLoader(dataset, batch_size=4, shuffle=True)
  batches_2 = [batch[0] for batch in loader_2]
  
  assert all(torch.equal(b1, b2) for b1, b2 in zip(batches_1, batches_2))
  
  non_det_1 = [batch[0] for batch in DataLoader(dataset, batch_size=4, shuffle=True)]
  non_det_2 = [batch[0] for batch in DataLoader(dataset, batch_size=4, shuffle=True)]
  assert not all(torch.equal(b1, b2) for b1, b2 in zip(non_det_1, non_det_2))

def test_deterministic_training():
  def run_training():
    set_seed(42)
    model = nn.Linear(4, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    inputs = torch.randn(8, 4)
    targets = torch.randn(8, 2)
    losses = []
    for _ in range(5):
      optimizer.zero_grad()
      outputs = model(inputs)
      loss = nn.functional.mse_loss(outputs, targets)
      loss.backward()
      optimizer.step()
      losses.append(loss.item())
    return [p.detach().clone() for p in model.parameters()], losses

  weights_1, losses_1 = run_training()
  weights_2, losses_2 = run_training()

  assert losses_1 == losses_2
  assert all(torch.equal(w1, w2) for w1, w2 in zip(weights_1, weights_2))

  
