from torch import nn
import torch
from torch.autograd import Function

class NeuralNetwork(nn.Module):
    """
    A feedforward neural network with configurable hidden-layer sizes.

    Each hidden layer uses a SiLU activation. The output layer is linear.

    Arguments:
    - input_size (int): The number of input features.
    - hidden_sizes (list of int): A list containing the sizes of each hidden layer.
    - output_size (int): The number of output features.
    """
    def __init__(self, input_size : int, hidden_sizes : list[int], output_size : int):
        super().__init__()
        layers = []
        last_size = input_size
        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(last_size, hidden_size))
            layers.append(nn.SiLU())
            last_size = hidden_size
        layers.append(nn.Linear(last_size, output_size))
        self.model = nn.Sequential(*layers)

    def forward(self, x : torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the network.
        
        Arguments:
        - x (torch.Tensor): Input tensor of shape (batch_size, input_size).

        Returns:
        - torch.Tensor: Output tensor of shape (batch_size, output_size).
        """
        return self.model(x)

class ParticleOriginNetwork(nn.Module):
    """
    Process particle and event features in separate branches, then combine them.

    Arguments:
    - particle_size (int): The number of features for each particle.
    - event_size (int): The number of features for each event.
    - particle_hidden_sizes (list of int): Hidden-layer sizes for the particle branch.
    - event_hidden_sizes (list of int): Hidden-layer sizes for the event branch.
    - consolidation_hidden_sizes (list of int): Hidden-layer sizes after the
      particle and event embeddings are concatenated.
    - output_size (int): The number of output features.

    Branch layers use layer normalization, SiLU activations, and dropout. The
    classifier's final layer is linear. ``forward`` squeezes a final singleton
    output dimension.
    """
    def __init__(
        self,
        particle_size : int,
        event_size : int,
        particle_hidden_sizes : list[int],
        event_hidden_sizes : list[int],
        consolidation_hidden_sizes : list[int],
        output_size : int,
    ):
        super().__init__()

        def _make_branch(input_size : int, hidden_sizes : list[int]) -> nn.Sequential:
            """
            Creates a sequential branch of layers for either particle or event features.

            Arguments:
            - input_size (int): The number of input features for the branch.
            - hidden_sizes (list of int): A list containing the sizes of each hidden layer for the branch.

            Returns:
            - nn.Sequential: The sequential branch of layers.
            """
            layers = []
            last_size = input_size
            for hidden_size in hidden_sizes:
                layers.extend([
                    nn.Linear(last_size, hidden_size),
                    nn.LayerNorm(hidden_size),
                    nn.SiLU(),
                    nn.Dropout(0.10),
                ])
                last_size = hidden_size
            return nn.Sequential(*layers)

        if not particle_hidden_sizes or not event_hidden_sizes:
            raise ValueError("Both hidden-size lists must contain at least one layer.")

        self.particle_branch = _make_branch(particle_size, particle_hidden_sizes)
        self.event_branch = _make_branch(event_size, event_hidden_sizes)
    
        consolidation_layers = []
        last_size = particle_hidden_sizes[-1] + event_hidden_sizes[-1]
        for i in range(len(consolidation_hidden_sizes) - 1):
            hidden_size = consolidation_hidden_sizes[i]
            consolidation_layers.extend([
                nn.Linear(last_size, hidden_size),
                nn.LayerNorm(hidden_size),
                nn.SiLU(),
                nn.Dropout(0.15),
            ])
            last_size = hidden_size
        hidden_size = consolidation_hidden_sizes[-1]
        consolidation_layers.extend([
            nn.Linear(last_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, output_size)
        ])

        self.classifier = nn.Sequential(*consolidation_layers)

    def encode(
        self,
        particle_features: torch.Tensor,
        event_features: torch.Tensor,
    ) -> torch.Tensor:
        """
        Encode particle and event features and concatenate their embeddings.

        Arguments:
        - particle_features (torch.Tensor): The features for the particle.
        - event_features (torch.Tensor): The features for the event.

        Returns:
        - torch.Tensor: The concatenated embeddings from the particle and event branches.
        """
        particle_embedding = self.particle_branch(particle_features)
        event_embedding = self.event_branch(event_features)

        return torch.cat(
            [particle_embedding, event_embedding],
            dim=-1,
        )

    def forward(self, particle_features : torch.Tensor, event_features : torch.Tensor) -> torch.Tensor:
        """
        Combine the particle and event branch outputs and run the classifier.

        Arguments:
        - particle_features (torch.Tensor): The features for the particle.
        - event_features (torch.Tensor): The features for the event.

        Returns:
        - torch.Tensor: The output of the classifier.
        """
        embedding = self.encode(
            particle_features,
            event_features,
        )
        return self.classifier(embedding).squeeze(-1)

class ParticlePairNetwork(nn.Module):
    """
    Process two particle feature vectors and event features in separate
    branches, then combine them for prediction.

    Arguments:
    - particle_size (int): The number of features for each particle.
    - event_size (int): The number of features for each event.
    - particle_hidden_sizes (list of int): Hidden-layer sizes for each particle branch.
    - event_hidden_sizes (list of int): Hidden-layer sizes for the event branch.
    - consolidation_hidden_sizes (list of int): Hidden-layer sizes for the
      combined classifier.
    - output_size (int): The number of output features.

    Hidden layers use layer normalization, SiLU activations, and dropout. The
    classifier's final layer is linear. ``forward`` squeezes a final singleton
    output dimension.
    """
    def __init__(
        self,
        particle_size : int,
        event_size : int,
        particle_hidden_sizes : list[int],
        event_hidden_sizes : list[int],
        consolidation_hidden_sizes : list[int],
        output_size : int,
    ):
        super().__init__()

        def _make_branch(input_size : int, hidden_sizes : list[int]) -> nn.Sequential:
            """
            Creates a sequential branch of layers for either particle or event features.

            Arguments:
            - input_size (int): The number of input features for the branch.
            - hidden_sizes (list of int): A list containing the sizes of each hidden layer for the branch.

            Returns:
            - nn.Sequential: The sequential branch of layers.
            """
            layers = []
            last_size = input_size
            for hidden_size in hidden_sizes:
                layers.extend([
                    nn.Linear(last_size, hidden_size),
                    nn.LayerNorm(hidden_size),
                    nn.SiLU(),
                    nn.Dropout(0.10),
                ])
                last_size = hidden_size
            return nn.Sequential(*layers)

        if not particle_hidden_sizes or not event_hidden_sizes:
            raise ValueError("Both hidden-size lists must contain at least one layer.")

        self.particle1_branch = _make_branch(particle_size, particle_hidden_sizes)
        self.particle2_branch = _make_branch(particle_size, particle_hidden_sizes)
        self.event_branch = _make_branch(event_size, event_hidden_sizes)

        consolidation_layers = []
        last_size = 2 * particle_hidden_sizes[-1] + event_hidden_sizes[-1]
        for hidden_size in consolidation_hidden_sizes:
            consolidation_layers.extend([
                nn.Linear(last_size, hidden_size),
                nn.LayerNorm(hidden_size),
                nn.SiLU(),
                nn.Dropout(0.15),
            ])
            last_size = hidden_size
        consolidation_layers.append(nn.Linear(last_size, output_size))

        self.classifier = nn.Sequential(*consolidation_layers)

    def encode(
        self,
        particle1_features: torch.Tensor,
        particle2_features: torch.Tensor,
        event_features: torch.Tensor,
    ) -> torch.Tensor:
        """
        Encode both particle feature vectors and event features, then
        concatenate their embeddings.

        Arguments:
        - particle1_features (torch.Tensor): The features for the first particle.
        - particle2_features (torch.Tensor): The features for the second particle.
        - event_features (torch.Tensor): The features for the event.

        Returns:
        - torch.Tensor: The concatenated embeddings from the particle and event branches.
        """
        particle1_embedding = self.particle1_branch(particle1_features)
        particle2_embedding = self.particle2_branch(particle2_features)
        event_embedding = self.event_branch(event_features)

        return torch.cat(
            [particle1_embedding, particle2_embedding, event_embedding],
            dim=-1,
        )

    def forward(self, particle1_features : torch.Tensor, particle2_features : torch.Tensor, event_features : torch.Tensor) -> torch.Tensor:
        """
        Combine the particle and event branch outputs and run the classifier.

        Arguments:
        - particle1_features (torch.Tensor): The features for the first particle.
        - particle2_features (torch.Tensor): The features for the second particle.
        - event_features (torch.Tensor): The features for the event.

        Returns:
        - torch.Tensor: The output of the classifier.
        """
        embedding = self.encode(
            particle1_features,
            particle2_features,
            event_features,
        )
        return self.classifier(embedding).squeeze(-1)

class GradientReversalFunction(Function):
    """
    Autograd implementation of a gradient-reversal operation.

    The forward pass returns the input unchanged. During backpropagation,
    the gradient with respect to the input is multiplied by -strength.

    Arguments:
    - features (torch.Tensor): The input features to the layer.
    - strength (float): The scalar by which to multiply the gradient during the backward pass.
    """
    @staticmethod
    def forward(ctx, features : torch.Tensor, strength : float):
        """
        Return ``features`` unchanged while storing the reversal strength.

        Arguments:
        - features (torch.Tensor): Input feature tensor.
        - strength (float): Gradient scaling factor.

        Returns:
        - torch.Tensor: The input features, unchanged in value.

        """
        ctx.strength = strength
        return features.clone()

    @staticmethod
    def backward(ctx, gradient : torch.Tensor):
        """
        Reverse and scale the gradient from the downstream operation.

        Arguments:
        - gradient (torch.Tensor): Gradient received from the downstream layer.

        Returns:
        - tuple[torch.Tensor, None]: Reversed feature gradient and no gradient
        for the scalar strength argument.
        """
        return -ctx.strength * gradient, None

class GradientReversal(nn.Module):
    """
    A module that implements a gradient reversal layer. This layer reverses the gradient during backpropagation, which is useful for adversarial training.

    Arguments:
    - strength (float): The scalar by which to multiply the gradient during the backward pass.
    """
    def __init__(self, strength: float = 1.0):
        super().__init__()
        self.strength = strength

    def forward(self, features : torch.Tensor) -> torch.Tensor:
        """
        Pass features through unchanged during the forward pass and reverse
        their gradient during backpropagation.

        Arguments:
        - features (torch.Tensor): Input feature representation.

        Returns:
        - torch.Tensor: The same feature values with gradient reversal enabled.
        """
        return GradientReversalFunction.apply(features, self.strength)

class DomainAdversary(nn.Module):
    """
    A neural network designed to predict the domain of input features. It is typically used in domain adaptation tasks, where the goal is to learn features that are invariant across different domains.
    The network consists of a simple feedforward architecture with one hidden layer and SiLU activation.

    Arguments:
    - embedding_size (int): The number of input features (size of the embedding).
    - domain_count (int): The number of output classes (domains) to predict.
    """
    def __init__(self, embedding_size : int, domain_count : int):
        super().__init__()

        self.model = nn.Sequential(
            nn.Linear(embedding_size, 32),
            nn.SiLU(),
            nn.Linear(32, domain_count),
        )

    def forward(self, embedding : torch.Tensor) -> torch.Tensor:
        """
        Predict domain logits from an embedding.

        Arguments:
        - embedding (torch.Tensor): Input embedding of shape
        ``(batch_size, embedding_size)``.

        Returns:
        - torch.Tensor: Domain logits of shape
        ``(batch_size, domain_count)``.
        """
        return self.model(embedding)


class DetectorGraphTransformer(nn.Module):
    """
    Encode detector cells, tracks, flat particle features, and event features.

    Cell and track inputs use sequences with shape ``(batch, nodes,
    features)``. Flattened vectors with shape ``(batch, values)`` remain
    supported for compatibility; pass the number of fields per node through
    ``cell_features_per_node`` and ``track_features_per_node``. Flattened
    vectors are interpreted in field-major order.
    Flat and event features each become a context token. Padding masks use
    ``True`` for padded nodes.

    If ``cell_position_indices`` and ``cell_neighbors`` are provided, cell
    self-attention is restricted to each cell and its nearest geometric
    neighbors; all nodes can still attend to the global and context tokens.
    Pass raw cell coordinates through ``cell_positions`` when the model inputs
    are normalized.
    """

    def __init__(
        self,
        output_size: int,
        cell_features_per_node: int | None = None,
        track_features_per_node: int | None = None,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 4,
        dim_feedforward: int = 512,
        dropout: float = 0.1,
        cell_position_indices: tuple[int, ...] | None = None,
        cell_neighbors: int | None = None,
        cell_valid_index: int | None = None,
    ):
        super().__init__()
        if output_size <= 0:
            raise ValueError("output_size must be positive.")
        if d_model <= 0 or nhead <= 0 or d_model % nhead:
            raise ValueError("d_model must be positive and divisible by nhead.")
        if num_layers <= 0 or dim_feedforward <= 0:
            raise ValueError("num_layers and dim_feedforward must be positive.")
        if cell_features_per_node is not None and cell_features_per_node <= 0:
            raise ValueError("cell_features_per_node must be positive.")
        if track_features_per_node is not None and track_features_per_node <= 0:
            raise ValueError("track_features_per_node must be positive.")
        if (cell_position_indices is None) != (cell_neighbors is None):
            raise ValueError(
                "cell_position_indices and cell_neighbors must be provided together."
            )
        if cell_position_indices is not None and len(cell_position_indices) not in (2, 3):
            raise ValueError("cell_position_indices must contain two or three indices.")
        if cell_neighbors is not None and cell_neighbors <= 0:
            raise ValueError("cell_neighbors must be positive.")
        if cell_valid_index is not None and cell_valid_index < 0:
            raise ValueError("cell_valid_index must be non-negative.")

        self.cell_features_per_node = cell_features_per_node
        self.track_features_per_node = track_features_per_node
        self.cell_position_indices = cell_position_indices
        self.cell_neighbors = cell_neighbors
        self.cell_valid_index = cell_valid_index
        self.nhead = nhead

        self.cell_projection = nn.LazyLinear(d_model)
        self.track_projection = nn.LazyLinear(d_model)
        self.flat_projection = nn.LazyLinear(d_model)
        self.event_projection = nn.LazyLinear(d_model)
        self.cell_type = nn.Parameter(torch.zeros(1, 1, d_model))
        self.track_type = nn.Parameter(torch.zeros(1, 1, d_model))
        self.flat_type = nn.Parameter(torch.zeros(1, 1, d_model))
        self.event_type = nn.Parameter(torch.zeros(1, 1, d_model))
        self.class_token = nn.Parameter(torch.zeros(1, 1, d_model))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.classifier = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, output_size),
        )

    @staticmethod
    def _as_node_sequence(
        features: torch.Tensor | None,
        features_per_node: int | None,
        name: str,
    ) -> torch.Tensor | None:
        if features is None:
            return None
        if features.ndim == 3:
            if features_per_node is not None and features.shape[-1] != features_per_node:
                raise ValueError(
                    f"{name} has {features.shape[-1]} features per node; "
                    f"expected {features_per_node}."
                )
            return features
        if features.ndim != 2:
            raise ValueError(
                f"{name} must have shape (batch, values) or (batch, nodes, features)."
            )
        if features.shape[-1] == 0:
            return features.new_empty(
                (features.shape[0], 0, features_per_node or 0)
            )
        if features_per_node is None:
            raise ValueError(
                f"{name} is flattened; configure its features-per-node value "
                "or pass a 3D node sequence."
            )
        if features.shape[-1] % features_per_node:
            raise ValueError(
                f"{name} width {features.shape[-1]} is not divisible by "
                f"features_per_node={features_per_node}."
            )
        return features.reshape(
            features.shape[0], features_per_node, -1
        ).transpose(1, 2)

    @staticmethod
    def _context_token(
        features: torch.Tensor | None,
        projection: nn.Module,
        type_embedding: torch.Tensor,
        name: str,
    ) -> torch.Tensor | None:
        if features is None:
            return None
        if features.ndim == 3 and features.shape[1] == 1:
            features = features[:, 0]
        if features.ndim != 2:
            raise ValueError(f"{name} must have shape (batch, features).")
        if features.shape[-1] == 0:
            return None
        return projection(features).unsqueeze(1) + type_embedding

    @staticmethod
    def _padding_mask(
        mask: torch.Tensor | None,
        features: torch.Tensor | None,
        name: str,
    ) -> torch.Tensor | None:
        if features is None or features.shape[1] == 0:
            if mask is not None and mask.numel():
                raise ValueError(f"{name} was provided without corresponding nodes.")
            return None
        if mask is None:
            return torch.zeros(
                features.shape[:2], dtype=torch.bool, device=features.device
            )
        if mask.shape != features.shape[:2]:
            raise ValueError(
                f"{name} must have shape {tuple(features.shape[:2])}."
            )
        return mask.to(device=features.device, dtype=torch.bool)

    def _graph_attention_mask(
        self,
        cell_features: torch.Tensor | None,
        cell_positions: torch.Tensor | None,
        cell_padding_mask: torch.Tensor | None,
        sequence_length: int,
        cell_start: int,
    ) -> torch.Tensor | None:
        if self.cell_position_indices is None or cell_features is None:
            return None
        if cell_features.shape[1] == 0:
            return None
        if self.cell_neighbors is None:
            raise ValueError("cell_neighbors is required for geometric attention.")

        feature_count = cell_features.shape[-1]
        if min(self.cell_position_indices) < 0 or max(self.cell_position_indices) >= feature_count:
            raise ValueError(
                "cell_position_indices must refer to features in each cell."
            )

        positions = (
            cell_features[..., list(self.cell_position_indices)]
            if cell_positions is None
            else cell_positions
        )
        if positions.shape[:2] != cell_features.shape[:2]:
            raise ValueError("cell_positions must match the cell batch and node dimensions.")
        if positions.shape[-1] != len(self.cell_position_indices):
            raise ValueError(
                "cell_positions must contain the configured number of coordinates."
            )
        distances = torch.cdist(positions, positions)
        if cell_padding_mask is not None:
            distances = distances.masked_fill(
                cell_padding_mask.unsqueeze(1), float("inf")
            )
        neighbor_count = min(self.cell_neighbors + 1, cell_features.shape[1])
        nearest = distances.topk(neighbor_count, dim=-1, largest=False).indices
        connected = torch.zeros_like(distances, dtype=torch.bool)
        connected.scatter_(-1, nearest, True)
        connected = connected | connected.transpose(1, 2)
        connected.diagonal(dim1=1, dim2=2).fill_(True)

        batch_size = cell_features.shape[0]
        blocked = torch.zeros(
            (batch_size, sequence_length, sequence_length),
            dtype=torch.bool,
            device=cell_features.device,
        )
        cell_end = cell_start + cell_features.shape[1]
        blocked[:, cell_start:cell_end, cell_start:cell_end] = ~connected
        return blocked.repeat_interleave(self.nhead, dim=0)

    def encode(
        self,
        cell_features: torch.Tensor | None,
        track_features: torch.Tensor | None,
        flat_features: torch.Tensor | None,
        event_features: torch.Tensor | None,
        cell_padding_mask: torch.Tensor | None = None,
        track_padding_mask: torch.Tensor | None = None,
        cell_positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return the transformer embedding represented by its class token."""
        inputs = [
            features
            for features in (
                cell_features,
                track_features,
                flat_features,
                event_features,
            )
            if features is not None
        ]
        if not inputs or any(features.ndim < 2 for features in inputs):
            raise ValueError("At least one batched input tensor is required.")
        batch_size = inputs[0].shape[0]
        if any(features.shape[0] != batch_size for features in inputs):
            raise ValueError("All input modalities must have the same batch size.")

        cells = self._as_node_sequence(
            cell_features, self.cell_features_per_node, "cell_features"
        )
        tracks = self._as_node_sequence(
            track_features, self.track_features_per_node, "track_features"
        )
        cell_mask = self._padding_mask(
            cell_padding_mask, cells, "cell_padding_mask"
        )
        track_mask = self._padding_mask(
            track_padding_mask, tracks, "track_padding_mask"
        )

        tokens = [self.class_token.expand(batch_size, -1, -1)]
        padding_masks = [
            torch.zeros((batch_size, 1), dtype=torch.bool, device=tokens[0].device)
        ]
        cell_start = 1
        if cells is not None and cells.shape[1]:
            tokens.append(self.cell_projection(cells) + self.cell_type)
            padding_masks.append(
                cell_mask
                if cell_mask is not None
                else torch.zeros(cells.shape[:2], dtype=torch.bool, device=cells.device)
            )
        if tracks is not None and tracks.shape[1]:
            tokens.append(self.track_projection(tracks) + self.track_type)
            padding_masks.append(
                track_mask
                if track_mask is not None
                else torch.zeros(
                    tracks.shape[:2], dtype=torch.bool, device=tracks.device
                )
            )
        for features, projection, type_embedding, name in (
            (flat_features, self.flat_projection, self.flat_type, "flat_features"),
            (event_features, self.event_projection, self.event_type, "event_features"),
        ):
            token = self._context_token(features, projection, type_embedding, name)
            if token is not None:
                tokens.append(token)
                padding_masks.append(
                    torch.zeros((batch_size, 1), dtype=torch.bool, device=token.device)
                )

        sequence = torch.cat(tokens, dim=1)
        padding_mask = torch.cat(padding_masks, dim=1)
        attention_mask = self._graph_attention_mask(
            cells, cell_positions, cell_mask, sequence.shape[1], cell_start
        )
        encoded = self.transformer(
            sequence,
            mask=attention_mask,
            src_key_padding_mask=padding_mask,
        )
        return encoded[:, 0]

    def forward(
        self,
        cell_features: torch.Tensor | None,
        track_features: torch.Tensor | None,
        flat_features: torch.Tensor | None,
        event_features: torch.Tensor | None,
        cell_padding_mask: torch.Tensor | None = None,
        track_padding_mask: torch.Tensor | None = None,
        cell_positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return model outputs, squeezing the final dimension for scalar tasks."""
        embedding = self.encode(
            cell_features,
            track_features,
            flat_features,
            event_features,
            cell_padding_mask,
            track_padding_mask,
            cell_positions,
        )
        return self.classifier(embedding).squeeze(-1)
