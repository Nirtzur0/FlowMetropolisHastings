from __future__ import annotations

import pytest
import torch

from diffmcmc.proposal.nets import GaussianFourierProjection, ResNetBlock, TimeResNet
from tests.helpers.seeding import seed_all


pytestmark = pytest.mark.unit


def test_gaussian_fourier_projection__batch_input__returns_expected_shape() -> None:
    # Arrange
    seed_all(0)
    dim = 256
    layer = GaussianFourierProjection(embed_dim=dim, scale=10.0)
    t = torch.randn(10)

    # Act
    out = layer(t)

    # Assert
    assert out.shape == (10, dim)
    assert not layer.W.requires_grad


def test_resnet_block__forward__preserves_shape() -> None:
    # Arrange
    seed_all(0)
    batch_size = 5
    dim = 32
    time_dim = 64
    block = ResNetBlock(dim, time_dim)
    x = torch.randn(batch_size, dim)
    t_emb = torch.randn(batch_size, time_dim)

    # Act
    out = block(x, t_emb)

    # Assert
    assert out.shape == x.shape


def test_time_resnet__forward__preserves_shape() -> None:
    # Arrange
    seed_all(0)
    batch_size = 8
    dim = 16
    model = TimeResNet(dim)
    x = torch.randn(batch_size, dim)
    t = torch.rand(batch_size)

    # Act
    out = model(x, t)

    # Assert
    assert out.shape == x.shape


def test_time_resnet__time_changes__output_changes() -> None:
    # Arrange
    seed_all(0)
    dim = 16
    model = TimeResNet(dim)
    x = torch.randn(1, dim)
    t1 = torch.tensor([0.1])
    t2 = torch.tensor([0.2])

    # Act
    out1 = model(x, t1)
    out2 = model(x, t2)

    # Assert
    assert not torch.allclose(out1, out2), "Model output should depend on time t"


def test_time_resnet__backprop__input_and_parameters_receive_grads() -> None:
    # Arrange
    seed_all(0)
    dim = 16
    model = TimeResNet(dim)
    x = torch.randn(5, dim, requires_grad=True)
    t = torch.rand(5)

    # Act
    out = model(x, t)
    loss = out.sum()
    loss.backward()

    # Assert
    assert x.grad is not None
    for name, param in model.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, f"Parameter {name} missing gradient"

