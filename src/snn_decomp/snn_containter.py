from .utils import *


class SNNContainer:
    """
    Container class for SNN model architecture extraction and mathematical decomposition.

    This class takes a trained SNN model and automatically extracts:
    - Layer architecture and connectivity
    - LIF neuron parameters (tau, threshold, reset)
    - Layer indexing for mathematical formulation
    - Encoding scheme configuration
    """

    def __init__(
        self,
        model: nn.Module | str,
        encoding_scheme: str = "first-to-fire",
        time_steps: Optional[int] = None,
    ):
        """
        Initialize SNNContainer with a trained SNN model.

        Args:
            model: Trained SNN model (torch.nn.Module) or path to model file (str)
                  Note: For file paths, use .pth (state_dict) format for SNNs.
                  .pt format cannot save SNN models with surrogate gradients (unpicklable).
            encoding_scheme: Spike encoding scheme
                           ("first-to-fire", "rate-coding", "temporal-coding")
            time_steps: Number of simulation time steps (optional)
        """
        if isinstance(model, str):
            self.model = self._load_model_from_file(model)
        else:
            self.model = model

        self.encoding_scheme = encoding_scheme
        self.time_steps = time_steps

        self.layer_registry: Dict[int, Dict[str, Any]] = OrderedDict()
        self.lif_indices: List[int] = []
        self.layer_sequence: List[int] = []
        self.connectivity_graph: Dict[int, List[int]] = {}

        self._extract_architecture()

    def _load_model_from_file(self, model_path: str) -> nn.Module:
        """
        Load SNN model from file and normalize layer names to nn.Module style.

        IMPORTANT: SNN models with surrogate gradient functions cannot be saved in .pt format
        (the functions are unpicklable). Always use .pth (state_dict) format for SNNs.

        This method will auto-redirect .pt requests to .pth if available, or reconstruct
        models from state_dict using companion info files (e.g., conv_snn_info.pt).

        Args:
            model_path: Path to the saved model file (.pt or .pth)

        Returns:
            Loaded model with normalized layer names

        Raises:
            ValueError: If file cannot be loaded or required architecture info is missing
        """
        if not (model_path.endswith(".pt") or model_path.endswith(".pth")):
            raise ValueError("Model file must be .pt or .pth format")

        if model_path.endswith(".pt"):
            from pathlib import Path

            pth_file = Path(model_path).with_suffix(".pth")
            if pth_file.exists():
                print(
                    f"Note: .pt files cannot contain SNN models (unpicklable surrogate functions)."
                )
                print(f"Loading from {pth_file} instead...")
                model_path = str(pth_file)
            else:
                raise ValueError(
                    f".pt file found but SNN models cannot be saved in .pt format (surrogate functions are unpicklable). "
                    f"Please provide the .pth file (state_dict) instead: {pth_file}"
                )

        try:
            model = torch.load(model_path, map_location="cpu", weights_only=True)
        except Exception as e:
            try:
                model = torch.load(model_path, map_location="cpu", weights_only=False)
            except Exception as e2:
                raise ValueError(f"Failed to load model from {model_path}: {str(e2)}")

        if isinstance(model, dict):
            if "model_state_dict" in model:
                state_dict = model["model_state_dict"]
                model_class = model.get("model_class")
                model_args = model.get("model_args", {})

                if model_class:
                    if model_args:
                        loaded_model = model_class(**model_args)
                    else:
                        loaded_model = model_class()
                    loaded_model.load_state_dict(state_dict)
                    model = loaded_model
                else:
                    raise ValueError(
                        "Saved dict contains 'model_state_dict' but missing 'model_class' for reconstruction"
                    )
            elif all(isinstance(v, torch.Tensor) for v in model.values()):
                from pathlib import Path

                base_path = Path(model_path).parent
                info_file = base_path / "conv_snn_info.pt"

                if info_file.exists():
                    info = torch.load(info_file, map_location="cpu", weights_only=False)
                    from snn_pack.ConvSNN import ConvSNN
                    from snntorch import surrogate

                    loaded_model = ConvSNN(
                        input_size=info["input_size"],
                        conv_channels=info["conv_channels"],
                        kernel_sizes=info["kernel_sizes"],
                        beta=info["beta"],
                        spike_grad=surrogate.fast_sigmoid(),
                        num_classes=info.get("num_classes", 10),
                    )
                    loaded_model.load_state_dict(model)
                    model = loaded_model
                else:
                    raise ValueError(
                        f"State_dict file found but no model architecture info. "
                        f"Please save model architecture info (e.g., 'conv_snn_info.pt') in same directory, "
                        f"or use dict format with 'model_state_dict' and 'model_class' keys."
                    )
            else:
                raise ValueError(
                    f"Model file contains state_dict only. Please provide a full model saved with torch.save(model, path)"
                )

        if hasattr(model, "state_dict"):
            model = self._normalize_layer_names(model)

        return model

    def _normalize_layer_names(self, model: nn.Module) -> nn.Module:
        """
        Normalize layer names to standard nn.Module naming convention.
        Renames layers to follow patterns like: conv1, lif1, fc1, etc.

        Args:
            model: Model with potentially non-standard layer names

        Returns:
            Model with normalized layer names
        """
        layer_counters = {}

        for old_name, module in list(model.named_modules()):
            if old_name == "":
                continue

            layer_type = module.__class__.__name__.lower()

            if layer_type.startswith("conv"):
                base_name = "conv"
            elif layer_type in ["leaky", "synaptic", "alpha"]:
                base_name = "lif"
            elif layer_type.startswith("linear") or layer_type == "linear":
                base_name = "fc"
            elif layer_type.startswith("maxpool"):
                base_name = "pool"
            elif layer_type.startswith("relu"):
                base_name = "relu"
            elif layer_type.startswith("dropout"):
                base_name = "dropout"
            else:
                base_name = layer_type

            if base_name not in layer_counters:
                layer_counters[base_name] = 1
            else:
                layer_counters[base_name] += 1

            new_name = f"{base_name}{layer_counters[base_name]}"

            if old_name != new_name and "." not in old_name:
                parent = model
                setattr(parent, new_name, module)
                if hasattr(parent, old_name):
                    delattr(parent, old_name)

        return model

    def _extract_architecture(self) -> None:
        """
        Parse model architecture and build layer registry.
        Automatically identifies and indexes all layers including LIF neurons.
        """
        index = 0

        for name, module in self.model.named_modules():
            if name == "":
                continue

            layer_type = module.__class__.__name__
            is_spiking = isinstance(module, (Leaky, Synaptic, Alpha))

            layer_info = {
                "name": name,
                "type": layer_type,
                "module": module,
                "params": self._extract_layer_params(module),
                "input_shape": None,
                "output_shape": None,
                "is_spiking": is_spiking,
            }

            self.layer_registry[index] = layer_info
            self.layer_sequence.append(index)

            if is_spiking:
                self.lif_indices.append(index)

            index += 1

    def _extract_layer_params(self, module: nn.Module) -> Dict[str, Any]:
        """
        Extract parameters from a layer module.
        For LIF layers: tau, threshold, reset mechanism
        For standard layers: weights, biases
        """
        params = {}

        if isinstance(module, (Leaky, Synaptic, Alpha)):
            params["beta"] = module.beta.item() if hasattr(module, "beta") else None
            params["threshold"] = (
                module.threshold.item() if hasattr(module, "threshold") else 1.0
            )
            params["reset_mechanism"] = (
                module.reset_mechanism
                if hasattr(module, "reset_mechanism")
                else "subtract"
            )
            if hasattr(module, "alpha"):
                params["alpha"] = module.alpha.item()

        elif isinstance(module, (nn.Conv2d, nn.Linear)):
            if hasattr(module, "weight"):
                params["weight"] = module.weight.data.clone()
            if hasattr(module, "bias") and module.bias is not None:
                params["bias"] = module.bias.data.clone()

            if isinstance(module, nn.Conv2d):
                params["kernel_size"] = module.kernel_size
                params["stride"] = module.stride
                params["padding"] = module.padding

        return params

    def get_lif_layers(self) -> Dict[int, Dict[str, Any]]:
        """Return all LIF/spiking layer information."""
        return {idx: self.layer_registry[idx] for idx in self.lif_indices}

    def get_layer(self, index: int) -> Dict[str, Any]:
        """Retrieve specific layer by index."""
        if index not in self.layer_registry:
            raise KeyError(f"Layer index {index} not found in registry")
        return self.layer_registry[index]

    def get_mathematical_params(self) -> Dict[str, Any]:
        """
        Export parameters formatted for mathematical decomposition.
        Returns clean parameter dictionary for formal analysis.
        """
        math_params = {
            "encoding_scheme": self.encoding_scheme,
            "time_steps": self.time_steps,
            "num_layers": len(self.layer_sequence),
            "num_lif_layers": len(self.lif_indices),
            "layers": [],
        }

        for idx in self.layer_sequence:
            layer = self.layer_registry[idx]
            math_params["layers"].append(
                {
                    "index": idx,
                    "name": layer["name"],
                    "type": layer["type"],
                    "is_spiking": layer["is_spiking"],
                    "params": layer["params"],
                }
            )

        return math_params

    def to_dict(self) -> Dict[str, Any]:
        """Serialize container to dictionary for saving."""
        serialized = {
            "encoding_scheme": self.encoding_scheme,
            "time_steps": self.time_steps,
            "lif_indices": self.lif_indices,
            "layer_sequence": self.layer_sequence,
            "layers": {},
        }

        for idx, layer in self.layer_registry.items():
            serialized["layers"][idx] = {
                "name": layer["name"],
                "type": layer["type"],
                "is_spiking": layer["is_spiking"],
                "params": {
                    k: v.tolist() if isinstance(v, torch.Tensor) else v
                    for k, v in layer["params"].items()
                },
            }

        return serialized

    def __repr__(self) -> str:
        """String representation of the container."""
        return (
            f"SNNContainer(layers={len(self.layer_registry)}, "
            f"lif_layers={len(self.lif_indices)}, "
            f"encoding='{self.encoding_scheme}')"
        )

    def __str__(self) -> str:
        """User-friendly string representation with architecture details."""
        lines = [
            f"SNN Architecture Container",
            f"=" * 50,
            f"Encoding Scheme: {self.encoding_scheme}",
            f"Time Steps: {self.time_steps if self.time_steps else 'Not specified'}",
            f"Total Layers: {len(self.layer_registry)}",
            f"LIF Layers: {len(self.lif_indices)}",
            f"\nLayer Architecture:",
            f"-" * 50,
        ]

        for idx in self.layer_sequence:
            layer = self.layer_registry[idx]
            marker = "[LIF]" if layer["is_spiking"] else "     "
            lines.append(f"{marker} [{idx:2d}] {layer['name']:20s} ({layer['type']})")

        return "\n".join(lines)

    def __len__(self) -> int:
        """Return total number of layers."""
        return len(self.layer_registry)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        """Allow indexing to retrieve layers."""
        return self.get_layer(index)

    def __iter__(self):
        """Iterate over layer indices."""
        return iter(self.layer_sequence)

    def __contains__(self, index: int) -> bool:
        """Check if layer index exists in container."""
        return index in self.layer_registry
