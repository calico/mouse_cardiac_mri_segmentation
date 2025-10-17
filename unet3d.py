from typing import Dict, List, Tuple, Callable

import torch
from torch import nn


def get_conv_layer(
    in_channels: int,
    out_channels: int,
    kernel_size: int = 3,
    stride: int = 1,
    padding: int = 0,
    bias: bool = True,
    dim: int = 3,
) -> nn.Module:
    """
    Dispatches appropriate down conv_layer.
    Args:
        in_channels: number of channels in the input volume
        out_channels: number of channels in the output volume
        kernel_size: spatial size of the convolution kernel (same along all spatial dimensions)
        stride: stride of the convolution kernel (same along all spatial dimensions)
        padding: padding used in convolution (can be 'valid' or 'same')
        bias: whether the convolution layer needs a bias term
        dim: number of spatial dimensions

    Returns:
        The down conv layer.
    """

    return nn.Conv3d(
        in_channels,
        out_channels,
        kernel_size=kernel_size,
        stride=stride,
        padding=padding,
        bias=bias,
    )


def get_up_layer(
    in_channels: int,
    out_channels: int,
    kernel_size: int = 2,
    stride: int = 2,
    dim: int = 3,
    up_mode: str = "transposed",
) -> nn.Module:
    """
    Dispatches appropriate up_layer.
    Args:
        in_channels: number of channels in the input volume
        out_channels: number of channels in the output volume
        kernel_size: spatial size of the convolution kernel (same along all spatial dimensions)
        stride: stride of the convolution kernel (same along all spatial dimensions)
        dim: number of spatial dimensions
        up_mode: the upconvolution mode - currently supports transposed convolution or interpolation

    Returns:
        The up layer
    """

    if up_mode == "transposed":
        return nn.ConvTranspose3d(
            in_channels, out_channels, kernel_size=kernel_size, stride=stride
        )
    else:
        # mode can be bilinear, trilinear
        return nn.Upsample(scale_factor=2.0, mode=up_mode)


def get_activation(activation: str) -> nn.Module:
    """
    Dispatches appropriate activation function layer.
    Args:
        activation: the activation function type

    Returns:
        The activation function layer
    """
    activation_dispatch = {
        "relu": nn.ReLU(),
        "leaky": nn.LeakyReLU(negative_slope=0.1),
        "elu": nn.ELU(),
    }

    if activation not in activation_dispatch:
        raise KeyError("requested undefined activation function: {}".format(activation))

    return activation_dispatch[activation]


def get_normalization(normalization: str, num_channels: int, dim: int = 3) -> nn.Module:
    """
    Dispatches appropriate normalization layer.
    Args:
        normalization: the type of normalization
        num_channels: for conv-type layers, the number of channels (only one batch norm parameter for each channel)
        dim: spatial dimension size of the layer.

    Returns:
        The normalization layer
    """
    if dim != 3:
        raise ValueError("only supports 3D volumes, requested {}".format(str(dim)))

    normalization_dispatch = {
        "batch": nn.BatchNorm3d(num_channels),
        "instance": nn.InstanceNorm3d(num_channels),
    }

    if normalization not in normalization_dispatch:
        raise KeyError("requested undefined normalization function")

    return normalization_dispatch[normalization]


# Cropping to output shape in spatial dimensions
# This jit.script potentially makes the function execute faster at run-time
@torch.jit.script
def autocrop(
    encoder_tensor: torch.Tensor, decoder_tensor: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Center-crops the encoder_layer to the size of the decoder_layer,
    so that merging (concatenation) between levels/blocks is possible.
    This is always required for 'valid' padding.
    Args:
        encoder_tensor: the tensor output of corresponding encoder layer.
                        This must be >= decoder_tensor in each spatial dimensions.
                        They both must have the same number of channels
        decoder_tensor: the tensor output previous decoder layer

    Returns:
        The spatially cropped encoder_tensor and original decoder_tensor
    """
    assert encoder_tensor.dim() == 5, "the tensor needs to be NC(DHW)"
    assert decoder_tensor.dim() == 5, "the tensor needs to be NC(DHW)"
    assert (
        encoder_tensor.shape[:2] == encoder_tensor.shape[:2]
    ), "Batch size and number of channels need to match"

    en_shape = encoder_tensor.shape[2:]
    de_shape = decoder_tensor.shape[2:]

    assert all(
        [endim >= dedim for endim, dedim in zip(en_shape, de_shape)]
    ), "encoder layer needs to be bigger (or equal) than decoder layer for cropping to work"

    en_output = encoder_tensor[
        :,
        :,
        (en_shape[0] - de_shape[0]) // 2 : (en_shape[0] + de_shape[0]) // 2,
        (en_shape[1] - de_shape[1]) // 2 : (en_shape[1] + de_shape[1]) // 2,
        (en_shape[2] - de_shape[2]) // 2 : (en_shape[2] + de_shape[2]) // 2,
    ]

    return en_output, decoder_tensor


class DownBlock(nn.Module):
    """
    A helper module that performs 2 (regular/down) Convolutions and 1 MaxPool.
    An activation follows each convolution.
    A normalization layer follows each convolution.
    Returns both outputs - before and after pooling
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        pooling: bool = True,
        activation: str = "relu",
        normalization: str = "batch",
        dim: int = 3,
        conv_mode: str = "same",
        kernel_size: int = 3,
        dropout: bool = False,
    ) -> None:
        super().__init__()

        for key, arg in {
            "in_channels": in_channels,
            "out_channels": out_channels,
            "pooling": pooling,
            "activation": activation,
            "dim": dim,
            "normalization": normalization,
            "conv_mode": conv_mode,
            "kernel_size": kernel_size,
            "dropout": dropout,
        }.items():
            setattr(self, key, arg)

        # conv layers
        self.conv_1 = get_conv_layer(
            self.in_channels,
            self.out_channels,
            dim=self.dim,
            padding=self.padding,
            kernel_size=self.kernel_size,
        )
        self.conv_2 = get_conv_layer(
            self.out_channels,
            self.out_channels,
            dim=self.dim,
            padding=self.padding,
            kernel_size=self.kernel_size,
        )

        # activation layers
        self.act_1 = get_activation(self.activation)
        self.act_2 = get_activation(self.activation)

        # normalization
        if self.normalization:
            self.norm_1 = get_normalization(
                normalization=self.normalization,
                num_channels=self.out_channels,
                dim=self.dim,
            )
            self.norm_2 = get_normalization(
                normalization=self.normalization,
                num_channels=self.out_channels,
                dim=self.dim,
            )
        # pooling layer
        if self.pooling:
            self.pool = nn.MaxPool3d(kernel_size=2, stride=2, padding=0)

        # dropout
        if self.dropout:
            self.drop = nn.Dropout(p=0.5)

    @property
    def padding(self) -> int:
        if self.conv_mode == "valid":
            return 0
        elif self.conv_mode == "same":
            return self.kernel_size // 2
        else:
            raise ValueError(
                "only valid or same conv_mode supported, got {} instead".format(
                    str(self.conv_mode)
                )
            )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: Input from previous block (or input image if this is the 1st layer)

        Returns:
            - output of down block before pooling (this is used in skip connection)
            - output of down block after pooling
        """

        x = self.conv_1(x)
        x = self.act_1(x)
        if self.normalization:
            x = self.norm_1(x)

        x = self.conv_2(x)
        x = self.act_2(x)
        if self.normalization:
            x = self.norm_2(x)

        # store result before pooling
        # this is used in the skip connection to the corresponding up-block
        x_before_pooling = x
        if self.pooling:
            x = self.pool(x)

        if self.dropout:
            x = self.drop(x)

        return x, x_before_pooling


class UpBlock(nn.Module):
    """
    A helper Module that performs 1 UpConvolution/Upsample and 2 Convolutions.
    An activation follows each convolution (if UpConv is used, that layer also get's an activation layer).
    A normalization layer follows each convolution (if UpConv is used, that layer also get's a normalization layer).

    Accepts as input both activation from previous block, and skip connection from corresponding down block
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        activation: str = "relu",
        normalization: str = "batch",
        dim: int = 3,
        up_mode: str = "transposed",
        conv_mode: str = "same",
        kernel_size: int = 3,
        dropout: bool = False,
    ) -> None:
        super().__init__()

        for key, arg in {
            "in_channels": in_channels,
            "out_channels": out_channels,
            "activation": activation,
            "dim": dim,
            "normalization": normalization,
            "up_mode": up_mode,
            "conv_mode": conv_mode,
            "kernel_size": kernel_size,
            "dropout": dropout,
        }.items():
            setattr(self, key, arg)

        # dropout
        if self.dropout:
            self.drop = nn.Dropout(p=0.5)

        # up-convolution/up-sample layer
        self.up_0 = get_up_layer(self.in_channels, self.out_channels)

        # other convolutions
        self.conv_1 = get_conv_layer(
            2 * self.out_channels,
            self.out_channels,
            padding=self.padding,
            kernel_size=self.kernel_size,
        )
        self.conv_2 = get_conv_layer(
            self.out_channels,
            self.out_channels,
            padding=self.padding,
            kernel_size=self.kernel_size,
        )

        # activations
        self.act_0 = get_activation(self.activation)
        self.act_1 = get_activation(self.activation)
        self.act_2 = get_activation(self.activation)

        # normalization
        if self.normalization:
            self.norm_0 = get_normalization(
                normalization=self.normalization,
                num_channels=self.out_channels,
                dim=self.dim,
            )
            self.norm_1 = get_normalization(
                normalization=self.normalization,
                num_channels=self.out_channels,
                dim=self.dim,
            )
            self.norm_2 = get_normalization(
                normalization=self.normalization,
                num_channels=self.out_channels,
                dim=self.dim,
            )

    @property
    def padding(self) -> int:
        if self.conv_mode == "valid":
            return 0
        elif self.conv_mode == "same":
            return self.kernel_size // 2
        else:
            raise ValueError(
                "only valid or same conv_mode supported, got {} instead".format(
                    str(self.conv_mode)
                )
            )

    def forward(self, down_block_output: torch.tensor, x: torch.tensor) -> torch.Tensor:
        """
        Args:
            down_block_output: Output of corresponding UNet down block
            x: Input from previous layer.

        Returns:
            a torch.Tensor output of the up_block.
        """

        # pass through up layer
        if self.dropout:
            x = self.drop(x)
        x = self.up_0(x)
        x = self.act_0(x)
        if self.normalization:
            x = self.norm_0(x)

        # crop encoder layer (if needed)
        encoder_cropped, decoder_layer = autocrop(down_block_output, x)

        # concatenate
        x = torch.cat((encoder_cropped, decoder_layer), dim=1)

        # convolution blocks
        x = self.conv_1(x)
        x = self.act_1(x)
        if self.normalization:
            x = self.norm_1(x)

        x = self.conv_2(x)
        x = self.act_2(x)
        if self.normalization:
            x = self.norm_2(x)

        return x


class UNet3D(nn.Module):
    """
    Complete definition of a 3D UNet.
    """

    def __init__(
        self,
        in_channels: int,
        out_classes: int,
        k_size_list: List[int] = [3, 3, 3, 3],
        dropout_layers: List[int] = [2, 3],
        n_blocks: int = 4,
        start_filters: int = 32,
        activation: str = "relu",
        normalization: str = "instance",
        conv_mode: str = "same",
        up_mode: str = "transposed",
    ) -> None:

        super().__init__()

        for key, arg in {
            "in_channels": in_channels,
            "out_classes": out_classes,
            "activation": activation,
            "n_blocks": n_blocks,
            "start_filters": start_filters,
            "normalization": normalization,
            "conv_mode": conv_mode,
            "up_mode": up_mode,
            "k_size_list": k_size_list,
            "dropout_layers": dropout_layers,
        }.items():
            setattr(self, key, arg)

        # this is a 3D UNet
        self.dim = 3

        # Defaulting to kernel size = 3 when kernel size list is left None.
        if not k_size_list:
            k_size_list = [3] * n_blocks

        if len(k_size_list) != n_blocks:
            raise ValueError(
                f"Number of kernel sizes should be equal to the number of blocks. Found {len(k_size_list)} vs {n_blocks}"
            )

        if len(dropout_layers) > 0 and max(dropout_layers) >= n_blocks:
            raise ValueError(
                f"dropout_layers must be indexes between [0, num_blocks-1]. Found dropout_layers={dropout_layers} vs n_blocks={n_blocks}"
            )

        self.down_blocks = []
        self.up_blocks = []
        self.classification_heads = []

        num_filters_out = None
        for block_idx in range(self.n_blocks):
            # loop over down blocks
            num_filters_in = self.in_channels if block_idx == 0 else num_filters_out
            num_filters_out = self.start_filters * (2**block_idx)
            pooling = (
                True if block_idx < self.n_blocks - 1 else False
            )  # no pooling for last down block
            dropout = True if block_idx in self.dropout_layers else False

            down_block = DownBlock(
                in_channels=num_filters_in,
                out_channels=num_filters_out,
                pooling=pooling,
                activation=self.activation,
                normalization=self.normalization,
                conv_mode=self.conv_mode,
                dim=self.dim,
                kernel_size=k_size_list[block_idx],
                dropout=dropout,
            )

            self.down_blocks.append(down_block)

        for block_idx in range(self.n_blocks - 1):
            # loop over up blocks
            num_filters_in = num_filters_out
            num_filters_out = num_filters_in // 2
            dropout = (
                True
                if (self.n_blocks - block_idx - 2) in self.dropout_layers
                else False
            )

            up_block = UpBlock(
                in_channels=num_filters_in,
                out_channels=num_filters_out,
                activation=self.activation,
                normalization=self.normalization,
                conv_mode=self.conv_mode,
                dim=self.dim,
                up_mode=self.up_mode,
                kernel_size=k_size_list[block_idx],
                dropout=dropout,
            )

            self.up_blocks.append(up_block)

        # creates a list of binary (2 channel) classification heads - uses 1x1 convolutions
        for head_i in range(self.out_classes):
            head = get_conv_layer(
                in_channels=num_filters_out,
                out_channels=2,
                kernel_size=1,
                stride=1,
                padding=0,
                bias=True,
                dim=self.dim,
            )
            self.classification_heads.append(head)

        # add the list of modules to current module - this is needed to keep all
        # internal layers in gpu - if not the internal layers will be created in cpu and not moved to gpu
        self.down_blocks = nn.ModuleList(self.down_blocks)
        self.up_blocks = nn.ModuleList(self.up_blocks)
        self.classification_heads = nn.ModuleList(self.classification_heads)

        self.initialize_parameters()

        # set up MC dropout
        for module in self.modules():
            if isinstance(module, nn.Dropout):
                module.train()

    @staticmethod
    def weight_init(module: nn.Module, method: Callable, **kwargs) -> None:
        """
        Initialize "weight" like parameters of modules using given initialization method
        """
        if isinstance(
            module, (nn.Conv3d, nn.Conv2d, nn.ConvTranspose3d, nn.ConvTranspose2d)
        ):
            method(module.weight, **kwargs)

    @staticmethod
    def bias_init(module: nn.Module, method: Callable, **kwargs) -> None:
        """
        Initialize "bias" like parameters of modules using given initialization method
        """
        if isinstance(
            module, (nn.Conv3d, nn.Conv2d, nn.ConvTranspose3d, nn.ConvTranspose2d)
        ):
            method(module.bias, **kwargs)

    def initialize_parameters(
        self,
        method_weights: Callable = nn.init.xavier_uniform_,
        method_bias: Callable = nn.init.zeros_,
        kwargs_weights: Dict = {},
        kwargs_bias: Dict = {},
    ) -> None:
        """
        Run initialization over all sub-modules.
        Args:
            method_weights: Method to use for weight initialization. default: xavier initialization
            method_bias:  Method to use for bias initialization. default: all zeros
            kwargs_weights: optional kwargs for weight initializer
            kwargs_bias: optional kwargs for bias initializer
        """
        for module in self.modules():
            self.weight_init(module, method_weights, **kwargs_weights)
            self.bias_init(module, method_bias, **kwargs_bias)

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        """
        Args:
            x: Input image in NCDHW format

        Returns:
            Output of UNet3D for each classification_head - [NDHW_1, NDHW_2, ..., NDHW_C]
        """

        down_block_outputs = []
        for idx, down_block in enumerate(self.down_blocks):
            x, x_before_pooling = down_block(x)
            down_block_outputs.append(x_before_pooling)

        for idx, up_block in enumerate(self.up_blocks):
            down_block_output = down_block_outputs[self.n_blocks - 2 - idx]
            x = up_block(down_block_output, x)

        # x: output of the UNet3D backbone
        # not checkpointing the last block
        x_out = []
        for head in self.classification_heads:
            out = head(x)
            x_out.append(out)

        return x_out
