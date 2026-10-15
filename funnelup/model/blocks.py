import torch
import torch.nn as nn


def init_weights(
    module: nn.Module,
    initializer: str = "he_normal",
    nonlinearity: str = "tanh",
) -> None:
    """
    Initialize the neural net weights

    Parameters
    ----------
    module : nn.Module
        Layer to initialize
    initializer : str
        Weight initialization method
        Can be "he_normal", "he_uniform", "xavier_normal", "xavier_uniform"
    nonlinearity : str
        non linearity for he initialization
    """
    if isinstance(module, nn.Linear):
        if initializer.lower() == "he_normal":
            torch.nn.init.kaiming_normal_(
                module.weight, mode="fan_in", nonlinearity=nonlinearity
            )
        elif initializer.lower() == "he_uniform":
            torch.nn.init.kaiming_uniform_(
                module.weight, mode="fan_in", nonlinearity=nonlinearity
            )
        elif initializer.lower() == "xavier_normal":
            torch.nn.init.xavier_normal_(module.weight)
        elif initializer.lower() == "xavier_uniform":
            torch.nn.init.xavier_uniform_(module.weight)
        else:
            raise ValueError(f"Unknown initialization method: {initializer}")

        if module.bias is not None:
            torch.nn.init.zeros_(module.bias)


def activation_layer(activation_name: str) -> nn.Module:
    """
    Get the activation module from name.
    Case does not matter

    Parameters
    ----------
    activation_name : str
        Activation name.
        Must be one of: "swish", "sigmoid", "tanh", "elu", "selu", "gelu", "relu", "leakyrelu", "leaky-relu", "leaky_relu", "softplus", "identity", "linear"
    Returns
    -------
    outputs : nn.Module
        Activation layer
    """

    if activation_name.lower() == "swish" or activation_name.lower() == "silu":
        return nn.SiLU()
    elif activation_name.lower() == "sigmoid":
        return nn.Sigmoid()
    elif activation_name.lower() == "tanh":
        return nn.Tanh()
    elif activation_name.lower() == "elu":
        return nn.ELU()
    elif activation_name.lower() == "selu":
        return nn.SELU()
    elif activation_name.lower() == "gelu":
        return nn.GELU()
    elif activation_name.lower() == "softplus":
        return nn.Softplus()
    elif activation_name.lower() == "relu":
        return nn.ReLU()
    elif (
        activation_name.lower() == "leakyrelu"
        or activation_name.lower() == "leaky-relu"
        or activation_name.lower() == "leaky_relu"
    ):
        return nn.LeakyReLU()
    elif (
        activation_name.lower() == "identity"
        or activation_name.lower() == "linear"
    ):
        return nn.Identity()
    else:
        raise NotImplementedError


class DenseBlock(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        activation_name: str = "tanh",
        bias: bool = True,
        initializer: str = "he_normal",
        precision: torch.dtype = torch.float32,
    ):
        """
        Dense block with one linear layers and an activation function.

        Parameters
        ----------
        in_features : int
            Number of input features
        out_features : int
            Number of output features
        activation_name : str
            Activation name.
        bias: bool
            If set to False, the layer will not learn an additive bias. Default: True
        initializer: str
            Weight initialization method. Must be "he_normal", "he_uniform", "xavier_normal" or "xavier_uniform"
        precision : torch.dtype
            Precision for the weights of the neural net
        """
        super(DenseBlock, self).__init__()
        self.linear = nn.Linear(
            in_features, out_features, bias=True, dtype=precision
        )
        if (
            activation_name == ""
            or activation_name == "none"
            or activation_name is None
        ):
            activation_name = "identity"
        self.activation = activation_layer(activation_name)

        # Initialize the weights
        if activation_name.lower() in [
            "tanh",
            "relu",
            "leaky_relu",
            "selu",
            "sigmoid",
            "linear",
        ]:
            init_weights(
                self.linear,
                initializer=initializer,
                nonlinearity=activation_name.lower(),
            )
        else:
            init_weights(
                self.linear, initializer=initializer, nonlinearity="linear"
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of the dense block.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor
        Returns
        -------
        outputs : torch.Tensor
            Output tensor
        """
        out = self.linear(x)
        out = self.activation(out)
        return out


class ResidualBlock(nn.Module):
    def __init__(
        self,
        in_features: int,
        n_units: int,
        n_layers: int,
        activation_name: str = "tanh",
        initializer: str = "he_normal",
    ):
        """
        Residual block

        Parameters
        ----------
        in_features : int
            Number of input features
        n_units : int
            Layer size
        n_layers: int
            Number of layers
        activation_name : str
            Activation name.
        initializer: str
            Weight initialization method. Must be "he_normal", "he_uniform", "xavier_normal" or "xavier_uniform"
        """
        super(ResidualBlock, self).__init__()
        self.res_hidden_layers = []
        self.activation = activation_layer(activation_name)
        for il in range(n_layers):
            if il == 0:
                self.res_hidden_layers.append(
                    DenseBlock(
                        in_features=in_features,
                        out_features=n_units,
                        activation_name="identity",
                    )
                )
            else:
                self.res_hidden_layers.append(
                    DenseBlock(
                        in_features=n_units,
                        out_features=n_units,
                        activation_name="identity",
                    )
                )
            if not il == n_layers - 1:
                self.res_hidden_layers.append(
                    activation_layer(activation_name)
                )

        self.projection = None
        if in_features != n_units:
            self.projection = DenseBlock(
                in_features=in_features,
                out_features=n_units,
                activation_name="identity",
            )

        self.res_hidden_block = nn.Sequential(*self.res_hidden_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of the residual block.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor
        Returns
        -------
        outputs : torch.Tensor
            Output tensor
        """
        residual = x  # Save input for skip connection

        out = self.res_hidden_block(x)

        # Apply projection if needed
        if self.projection:
            residual = self.projection(residual)

        # Add skip connection
        out += residual
        return self.activation(out)


class GradientPathologyBlock(nn.Module):
    def __init__(
        self,
        in_features: int,
        n_blocks: int,
        n_units: int,
        activation_name: str = "tanh",
    ):
        """
        Gradient Pathology Block

        Parameters
        ----------
        in_features : int
            Number of input features
        n_blocks: int
        n_units: int
        activation_name : str
            Activation name.
        """
        super(GradientPathologyBlock, self).__init__()
        self.dense_u = DenseBlock(in_features, n_units, activation_name)
        self.dense_v = DenseBlock(in_features, n_units, activation_name)
        self.dense_h = DenseBlock(in_features, n_units, activation_name)

        self.dense_z = nn.ModuleList()
        for i_block in range(n_blocks - 1):
            self.dense_z.append(DenseBlock(n_units, n_units, activation_name))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of the gradient pathology block.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor
        Returns
        -------
        outputs : torch.Tensor
            Output tensor
        """
        u = self.dense_u(x)
        v = self.dense_v(x)
        h = self.dense_h(x)

        for lay in self.dense_z:
            z = lay(h)
            h = (1.0 - z) * u + z * v

        return h


def single_layer(
    activation_name: str, *linear_args, **linear_kwargs
) -> list[nn.Module]:
    """
    Creates a list of layers containing a linear layer and an activation.

    Parameters
    ----------
    activation_name : str
        Activation name.
        Must be one of: "swish", "sigmoid", "tanh", "elu", "selu", "gelu", "relu", "leakyrelu", "leaky-relu", "leaky_relu", "softplus"
    *linear_args:
        Positional arguments for nn.Linear.
    **linear_kwargs:
        Keyword arguments for nn.Linear.

    Returns
    -------
    layers : list[nn.Module]
        List of layers
    """

    layers = []
    layers.append(nn.Linear(*linear_args, **linear_kwargs))
    layers.append(activation_layer(activation_name))

    return layers


def pre_resblock(
    activation_name: str, pre_unit: int, res_unit: int
) -> list[nn.Module]:
    """
    Creates a list of layers preparing the use of a residual block.

    Parameters
    ----------
    activation_name : str
        Activation name.
        Must be one of: "swish", "sigmoid", "tanh", "elu", "selu", "gelu", "relu", "leakyrelu", "leaky-relu", "leaky_relu", "softplus"
    pre_unit : int
        Size of layer that precedes the residual block
    res_unit: int
        Size of the residual block layer

    Returns
    -------
    layers : list[nn.Module]
        List of layers
    """
    layers = []
    if not pre_unit == res_unit:
        layers += single_layer(activation_name, pre_unit, res_unit)
    else:
        layers += [activation_layer(activation_name)]
    return layers
