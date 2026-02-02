"""
Monte Carlo reliability analysis for hydrogen fast-fill operations.
Propagates parameter uncertainties to quantify compliance probability.

Reference: Chiramel, B. (2025). Multi-fidelity thermal simulation framework for 
           hydrogen fast-fill operations with Monte Carlo reliability analysis.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Callable
import warnings

from .simulation import TankConfig, FillConfig, run_simulation, SimulationResult


# =============================================================================
# SAE J2601 LIMITS
# =============================================================================

SAE_T_MAX = 85.0    # Maximum gas temperature [°C]
SAE_T_MIN = -40.0   # Minimum pre-cooling temperature [°C]


# =============================================================================
# UNCERTAINTY DISTRIBUTIONS
# =============================================================================

@dataclass
class UncertaintyConfig:
    """
    Parameter uncertainty distributions for Monte Carlo analysis.
    
    All parameters assumed normally distributed with specified mean and std.
    """
    # Heat transfer coefficient
    h_conv_mean: float = 850.0
    h_conv_std: float = 85.0       # 10% uncertainty
    h_conv_min: float = 100.0      # Physical lower bound
    
    # Inlet temperature
    T_inlet_mean: float = 253.15   # -20°C
    T_inlet_std: float = 3.0       # ±3°C
    
    # Ambient temperature
    T_ambient_mean: float = 298.15  # 25°C
    T_ambient_std: float = 5.0      # ±5°C
    
    # Fill time
    fill_time_mean: float = 300.0
    fill_time_std: float = 30.0     # 10% uncertainty
    fill_time_min: float = 60.0     # Minimum 1 minute
    
    # Wall properties
    cp_wall_mean: float = 1200.0
    cp_wall_std: float = 100.0
    cp_wall_min: float = 500.0


# =============================================================================
# MONTE CARLO RESULTS
# =============================================================================

@dataclass
class MonteCarloResult:
    """Container for Monte Carlo analysis results."""
    n_samples: int
    n_valid: int
    T_max_samples: np.ndarray
    T_final_samples: np.ndarray
    mass_samples: np.ndarray
    compliance_samples: np.ndarray
    
    # Statistics (computed in __post_init__)
    T_max_mean: float = field(init=False)
    T_max_std: float = field(init=False)
    T_max_P5: float = field(init=False)
    T_max_P50: float = field(init=False)
    T_max_P95: float = field(init=False)
    T_max_min: float = field(init=False)
    T_max_max: float = field(init=False)
    reliability: float = field(init=False)
    margin_P95: float = field(init=False)
    
    def __post_init__(self):
        T = self.T_max_samples
        self.T_max_mean = float(np.mean(T))
        self.T_max_std = float(np.std(T))
        self.T_max_P5 = float(np.percentile(T, 5))
        self.T_max_P50 = float(np.percentile(T, 50))
        self.T_max_P95 = float(np.percentile(T, 95))
        self.T_max_min = float(np.min(T))
        self.T_max_max = float(np.max(T))
        self.reliability = float(np.mean(self.compliance_samples) * 100)
        self.margin_P95 = SAE_T_MAX - self.T_max_P95
    
    def summary(self) -> str:
        """Generate text summary of results."""
        status = "COMPLIANT" if self.reliability >= 95 else "NON-COMPLIANT"
        return f"""
Monte Carlo Analysis Summary (N={self.n_valid})
{'='*50}
Peak Temperature Statistics:
  Mean ± Std:  {self.T_max_mean:.1f} ± {self.T_max_std:.1f}°C
  P5 / P95:    {self.T_max_P5:.1f} / {self.T_max_P95:.1f}°C
  Min / Max:   {self.T_max_min:.1f} / {self.T_max_max:.1f}°C

SAE J2601 Compliance:
  Limit:       {SAE_T_MAX}°C
  Reliability: {self.reliability:.1f}%
  Margin@P95:  {self.margin_P95:+.1f}°C
  Status:      {status}
"""
    
    def to_dict(self) -> Dict:
        """Export statistics as dictionary."""
        return {
            'n_samples': self.n_samples,
            'n_valid': self.n_valid,
            'T_max_mean': self.T_max_mean,
            'T_max_std': self.T_max_std,
            'T_max_P5': self.T_max_P5,
            'T_max_P50': self.T_max_P50,
            'T_max_P95': self.T_max_P95,
            'reliability': self.reliability,
            'margin_P95': self.margin_P95,
        }


# =============================================================================
# MONTE CARLO ENGINE
# =============================================================================

def run_monte_carlo(
    n_samples: int = 500,
    base_tank: TankConfig = None,
    base_fill: FillConfig = None,
    uncertainty: UncertaintyConfig = None,
    seed: int = 42,
    progress_callback: Callable[[int, int], None] = None
) -> MonteCarloResult:
    """
    Run Monte Carlo reliability analysis for SAE J2601 compliance.
    
    Samples uncertain parameters from normal distributions and runs
    thermal simulations to quantify compliance probability.
    
    Args:
        n_samples: Number of Monte Carlo samples (default: 500)
        base_tank: Base tank configuration
        base_fill: Base fill configuration
        uncertainty: Uncertainty distributions
        seed: Random seed for reproducibility
        progress_callback: Optional callback(current, total) for progress updates
    
    Returns:
        MonteCarloResult with statistics and sample arrays
    
    Example:
        >>> result = run_monte_carlo(n_samples=500)
        >>> print(f"Reliability: {result.reliability:.1f}%")
        >>> print(f"P95 Temperature: {result.T_max_P95:.1f}°C")
    """
    np.random.seed(seed)
    
    if base_tank is None:
        base_tank = TankConfig()
    if base_fill is None:
        base_fill = FillConfig()
    if uncertainty is None:
        uncertainty = UncertaintyConfig()
    
    # Storage arrays
    T_max_samples = []
    T_final_samples = []
    mass_samples = []
    compliance_samples = []
    
    for i in range(n_samples):
        # Sample uncertain parameters
        h_conv = max(uncertainty.h_conv_min, 
                     np.random.normal(uncertainty.h_conv_mean, uncertainty.h_conv_std))
        T_inlet = np.random.normal(uncertainty.T_inlet_mean, uncertainty.T_inlet_std)
        T_ambient = np.random.normal(uncertainty.T_ambient_mean, uncertainty.T_ambient_std)
        fill_time = max(uncertainty.fill_time_min,
                       np.random.normal(uncertainty.fill_time_mean, uncertainty.fill_time_std))
        cp_wall = max(uncertainty.cp_wall_min,
                     np.random.normal(uncertainty.cp_wall_mean, uncertainty.cp_wall_std))
        
        # Create sampled configurations
        tank = TankConfig(
            volume=base_tank.volume,
            mass_wall=base_tank.mass_wall,
            cp_wall=cp_wall,
            h_conv=h_conv,
            area_internal=base_tank.area_internal,
            U_external=base_tank.U_external,
            area_external=base_tank.area_external
        )
        
        fill = FillConfig(
            P_initial=base_fill.P_initial,
            P_final=base_fill.P_final,
            T_inlet=T_inlet,
            T_ambient=T_ambient,
            fill_time=fill_time
        )
        
        try:
            # Run simulation
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                result = run_simulation(tank=tank, fill=fill)
            
            T_max_samples.append(result.T_max_C)
            T_final_samples.append(result.T_final_C)
            mass_samples.append(result.mass_final)
            compliance_samples.append(result.is_compliant())
            
        except Exception:
            # Skip failed simulations
            T_max_samples.append(np.nan)
            T_final_samples.append(np.nan)
            mass_samples.append(np.nan)
            compliance_samples.append(False)
        
        # Progress callback
        if progress_callback and (i + 1) % 50 == 0:
            progress_callback(i + 1, n_samples)
    
    # Convert to arrays and filter NaN
    T_max = np.array(T_max_samples)
    T_final = np.array(T_final_samples)
    mass = np.array(mass_samples)
    compliance = np.array(compliance_samples)
    
    valid = ~np.isnan(T_max)
    
    return MonteCarloResult(
        n_samples=n_samples,
        n_valid=int(np.sum(valid)),
        T_max_samples=T_max[valid],
        T_final_samples=T_final[valid],
        mass_samples=mass[valid],
        compliance_samples=compliance[valid]
    )


# =============================================================================
# SENSITIVITY ANALYSIS
# =============================================================================

def sensitivity_analysis(
    base_tank: TankConfig = None,
    base_fill: FillConfig = None,
    parameter: str = 'h_conv',
    values: List[float] = None
) -> Dict[str, List]:
    """
    Run sensitivity analysis on a single parameter.
    
    Args:
        base_tank: Base tank configuration
        base_fill: Base fill configuration
        parameter: Parameter to vary ('h_conv', 'T_inlet', 'fill_time')
        values: List of parameter values to test
    
    Returns:
        Dictionary with parameter values and corresponding peak temperatures
    """
    if base_tank is None:
        base_tank = TankConfig()
    if base_fill is None:
        base_fill = FillConfig()
    
    if values is None:
        if parameter == 'h_conv':
            values = [100, 200, 300, 500, 700, 850, 1000]
        elif parameter == 'T_inlet':
            values = [233.15, 243.15, 253.15, 263.15, 273.15]  # -40 to 0°C
        elif parameter == 'fill_time':
            values = [180, 240, 300, 360, 420, 480]
    
    results = {'values': [], 'T_max': [], 'compliant': []}
    
    for val in values:
        if parameter == 'h_conv':
            tank = TankConfig(h_conv=val)
            fill = base_fill
        elif parameter == 'T_inlet':
            tank = base_tank
            fill = FillConfig(T_inlet=val)
        elif parameter == 'fill_time':
            tank = base_tank
            fill = FillConfig(fill_time=val)
        else:
            raise ValueError(f"Unknown parameter: {parameter}")
        
        sim = run_simulation(tank=tank, fill=fill)
        
        results['values'].append(val)
        results['T_max'].append(sim.T_max_C)
        results['compliant'].append(sim.is_compliant())
    
    return results


# =============================================================================
# VALIDATION
# =============================================================================

if __name__ == "__main__":
    print("Monte Carlo Reliability Analysis")
    print("=" * 50)
    
    def progress(current, total):
        print(f"  Progress: {current}/{total}")
    
    result = run_monte_carlo(n_samples=100, progress_callback=progress)
    print(result.summary())
