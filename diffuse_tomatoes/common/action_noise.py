"""Action noise generators for policy robustness testing.

This module provides noise generators that add perturbations to robot actions:
- Range-based scaling: Scales noise by per-joint action ranges from training data
- Colored noise: Temporally correlated noise for somewhat realistic disturbances
"""

import numpy as np


class ColoredNoiseGenerator:
    """Generates temporally correlated colored noise.

    Uses the Ornstein-Uhlenbeck process to generate noise with temporal correlation,
    which is more realistic than white noise for modeling real-world disturbances.
    """

    def __init__(self, dim: int, theta: float = 0.15, sigma: float = 0.2, dt: float = 1.0):
        """Initialize the colored noise generator.

        Args:
            dim: Dimensionality of the noise (number of joints)
            theta: Mean reversion rate (higher = less correlation, approaches white noise)
            sigma: Volatility/scale of the noise
            dt: Time step duration
        """
        self.dim = dim
        self.theta = theta
        self.sigma = sigma
        self.dt = dt
        self.state = np.zeros(dim, dtype=np.float64)

    def reset(self):
        """Reset the noise state to zero."""
        self.state = np.zeros(self.dim, dtype=np.float64)

    def sample(self) -> np.ndarray:
        """Generate the next noise sample.

        Returns:
            Noise vector of shape (dim,)
        """
        # Ornstein-Uhlenbeck process:
        # dx = -theta * x * dt + sigma * sqrt(dt) * dW
        # where dW is standard Brownian motion
        dx = -self.theta * self.state * self.dt + \
             self.sigma * np.sqrt(self.dt) * np.random.randn(self.dim)
        self.state += dx
        return self.state.copy()


class PinkNoiseGenerator:
    """Generates pink noise (1/f noise) using the Voss-McCartney algorithm.

    Pink noise has equal energy per octave, making it more natural than white noise
    for many physical processes.
    """

    def __init__(self, dim: int, num_octaves: int = 8):
        """Initialize the pink noise generator.

        Args:
            dim: Dimensionality of the noise (number of joints)
            num_octaves: Number of octaves for pink noise generation (higher = more correlation)
        """
        self.dim = dim
        self.num_octaves = num_octaves
        self.octaves = np.zeros((num_octaves, dim), dtype=np.float64)
        self.counters = np.zeros(self.num_octaves, dtype=np.int64)

    def reset(self):
        """Reset the noise state."""
        self.octaves = np.zeros((self.num_octaves, self.dim), dtype=np.float64)
        self.counters = np.zeros(self.num_octaves, dtype=np.int64)

    def sample(self) -> np.ndarray:
        """Generate the next pink noise sample.

        Returns:
            Noise vector of shape (dim,)
        """
        # Update octaves based on their update frequencies
        for i in range(self.num_octaves):
            if self.counters[i] % (2 ** i) == 0:
                self.octaves[i] = np.random.randn(self.dim)
            self.counters[i] += 1

        # Average the octaves to get unit variance pink noise
        # Mean of N independent N(0,1) variables has variance 1/N
        # So we need to scale by sqrt(N) to get back to unit variance
        # Taking the mean (dividing by N) gives us smaller magnitude
        return np.mean(self.octaves, axis=0)


class RangeScaledNoiseGenerator:
    """Generates action noise scaled by per-joint action ranges from data.

    This scales noise for each joint based on the typical motion range of that joint
    in successful episodes. Unlike Jacobian scaling which is configuration-dependent,
    this provides consistent per-joint scaling based on training data statistics.
    """

    def __init__(
        self,
        action_dim: int,
        range_scales: np.ndarray = None,
        range_file: str = None,
        scale_percent: float = 0.1,
        noise_type: str = "white",
        colored_noise_params: dict = None,
    ):
        """Initialize the range-scaled noise generator.

        Args:
            action_dim: Number of action dimensions (joints)
            range_scales: Pre-computed per-joint scaling factors. If None, loads from file.
            range_file: Path to .npy file with per-joint range scales
            scale_percent: Fraction of range to use as noise scale (default: 0.1 = 10%)
            noise_type: Type of noise - "white", "ou" (Ornstein-Uhlenbeck), or "pink"
            colored_noise_params: Parameters for colored noise generator
        """
        self.action_dim = action_dim
        self.scale_percent = scale_percent
        self.noise_type = noise_type

        # Load or use provided range scales
        if range_scales is not None:
            self._scaling_factors = np.array(range_scales) * scale_percent
        elif range_file is not None:
            loaded = np.load(range_file)
            self._scaling_factors = loaded * scale_percent
            print(f"Loaded range scales from {range_file}: {self._scaling_factors}")
        else:
            # Default: uniform scaling (fallback)
            print("Warning: No range scales provided, using uniform scaling")
            self._scaling_factors = np.ones(action_dim) * 0.1 * scale_percent

        # Ensure correct dimension
        if len(self._scaling_factors) != action_dim:
            raise ValueError(
                f"Range scales dimension ({len(self._scaling_factors)}) "
                f"doesn't match action_dim ({action_dim})"
            )

        # Initialize noise generator
        if noise_type == "ou":
            params = colored_noise_params or {}
            self.noise_generator = ColoredNoiseGenerator(
                dim=action_dim,
                theta=params.get("theta", 0.15),
                sigma=params.get("sigma", 1.0),
                dt=params.get("dt", 1.0),
            )
        elif noise_type == "pink":
            params = colored_noise_params or {}
            self.noise_generator = PinkNoiseGenerator(
                dim=action_dim,
                num_octaves=params.get("num_octaves", 8),
            )
        else:  # white noise
            self.noise_generator = None

        # For compatibility with AnnealedNoiseGenerator
        self.base_scale = 1.0

    def reset(self):
        """Reset the noise generator state."""
        if self.noise_generator is not None:
            self.noise_generator.reset()

    def get_scaling_factors(self) -> np.ndarray:
        """Get the per-joint scaling factors."""
        return self._scaling_factors.copy()

    def sample(self, action: np.ndarray, **kwargs) -> np.ndarray:
        """Generate noise-perturbed action.

        Args:
            action: Original action vector
            **kwargs: Ignored (for API compatibility with JacobianScaledNoiseGenerator)

        Returns:
            Noisy action vector
        """
        # Generate base noise (unit variance)
        if self.noise_type == "white":
            base_noise = np.random.randn(self.action_dim)
        else:
            base_noise = self.noise_generator.sample()

        # Scale noise by per-joint factors and base_scale (for annealing compatibility)
        scaled_noise = base_noise * self._scaling_factors * self.base_scale

        return action + scaled_noise


class AnnealedNoiseGenerator:
    """Wraps another noise generator and anneals its scale over time."""

    def __init__(
        self,
        base_generator,
        initial_scale: float,
        final_scale: float,
        total_steps: int,
        annealing_type: str = "linear",
    ):
        """Initialize annealed noise generator.

        Args:
            base_generator: Underlying noise generator
            initial_scale: Starting noise scale
            final_scale: Ending noise scale
            total_steps: Total steps for annealing
            annealing_type: "linear", "exponential", or "cosine"
        """
        self.base_generator = base_generator
        self.initial_scale = initial_scale
        self.final_scale = final_scale
        self.total_steps = total_steps
        self.annealing_type = annealing_type
        self.current_step = 0

    def reset(self):
        """Reset the generator."""
        self.base_generator.reset()
        self.current_step = 0

    def get_current_scale(self) -> float:
        """Get the current annealing scale factor."""
        if self.current_step >= self.total_steps:
            return self.final_scale

        progress = self.current_step / self.total_steps

        if self.annealing_type == "linear":
            scale = self.initial_scale + (self.final_scale - self.initial_scale) * progress
        elif self.annealing_type == "exponential":
            # Exponential decay
            scale = self.initial_scale * (self.final_scale / self.initial_scale) ** progress
        elif self.annealing_type == "cosine":
            # Cosine annealing
            scale = self.final_scale + 0.5 * (self.initial_scale - self.final_scale) * \
                    (1 + np.cos(np.pi * progress))
        else:
            scale = self.initial_scale

        return scale

    def sample(self, action: np.ndarray, **kwargs) -> np.ndarray:
        """Generate noise-perturbed action with annealing.

        Args:
            action: Original action vector
            **kwargs: Additional arguments passed to base generator

        Returns:
            Noisy action vector
        """
        # Store original scale
        original_scale = self.base_generator.base_scale

        # Update scale based on annealing multiplier
        annealing_multiplier = self.get_current_scale()
        self.base_generator.base_scale = original_scale * annealing_multiplier

        # Generate sample
        noisy_action = self.base_generator.sample(action, **kwargs)

        # Restore original scale
        self.base_generator.base_scale = original_scale

        # Increment step counter
        self.current_step += 1

        return noisy_action
