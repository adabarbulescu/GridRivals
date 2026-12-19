from __future__ import annotations

from torch import Tensor, nn


class ScratchNet(nn.Module):
    INPUT_CHANNELS = 5
    BOARD_SIZE = 15
    ACTIONS = 4
    HIDDEN_CHANNELS = 24
    BOTTLENECK = 16

    def __init__(self) -> None:
        super().__init__()

        self.conv1 = nn.Conv2d(
            in_channels=self.INPUT_CHANNELS,
            out_channels=self.HIDDEN_CHANNELS,
            kernel_size=3,
            padding=1,
            dilation=1,
        )

        self.conv2 = nn.Conv2d(
            in_channels=self.HIDDEN_CHANNELS,
            out_channels=self.HIDDEN_CHANNELS,
            kernel_size=3,
            padding=2,
            dilation=2,
        )

        self.conv3 = nn.Conv2d(
            in_channels=self.HIDDEN_CHANNELS,
            out_channels=self.HIDDEN_CHANNELS,
            kernel_size=3,
            padding=4,
            dilation=4,
        )

        self.activation = nn.ReLU()
        self.flatten = nn.Flatten()

        self.decision_layer = nn.Linear(
            in_features=self.HIDDEN_CHANNELS * self.BOARD_SIZE * self.BOARD_SIZE,
            out_features=self.BOTTLENECK,
        )

        self.action_layer = nn.Linear(
            in_features=self.BOTTLENECK,
            out_features=self.ACTIONS,
        )

    def forward(self, grid: Tensor) -> Tensor:
        x = self.activation(self.conv1(grid))
        x = self.activation(self.conv2(x))
        x = self.activation(self.conv3(x))

        x = self.flatten(x)
        x = self.activation(self.decision_layer(x))

        return self.action_layer(x)
