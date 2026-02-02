"""
H2 Fast-Fill Thermal Simulator
==============================

A multi-fidelity simulation framework for hydrogen fast-fill operations
in Type IV composite tanks with Monte Carlo reliability analysis.

Modules:
    thermodynamics: Peng-Robinson EOS for hydrogen real-gas behavior
    simulation: ODE-based thermal model for fast-fill operations
    monte_carlo: Reliability analysis with uncertainty propagation

Example:
    >>> from src import run_simulation, run_monte_carlo
    >>> 
    >>> # Run single simulation
    >>> result = run_simulation()
    >>> print(f"Peak temperature: {result.T_max_C:.1f}°C")
    >>> 
    >>> # Run Monte Carlo analysis
    >>> mc = run_monte_carlo(n_samples=500)
    >>> print(f"Reliability: {mc.reliability:.1f}%")

Reference:
    Chiramel, B. (2025). Multi-fidelity thermal simulation framework for 
    hydrogen fast-fill operations in Type IV composite tanks with Monte 
    Carlo reliability analysis.
"""

from .thermodynamics import (
    peng_robinson_z,
    hydrogen_density,
    hydrogen_cp,
    hydrogen_cv,
    PengRobinsonParams,
    H2_TC, H2_PC, H2_OMEGA, R_GAS, M_H2
)

from .simulation import (
    TankConfig,
    FillConfig,
    SimulationResult,
    run_simulation,
    pressure_ramp,
    mass_flow_rate,
    PRESET_CONFIGS
)

from .monte_carlo import (
    UncertaintyConfig,
    MonteCarloResult,
    run_monte_carlo,
    sensitivity_analysis,
    SAE_T_MAX, SAE_T_MIN
)

__version__ = "1.0.0"
__author__ = "Bosco Chiramel"
__email__ = "bosco8b4824@gmail.com"

__all__ = [
    # Thermodynamics
    'peng_robinson_z',
    'hydrogen_density',
    'hydrogen_cp',
    'hydrogen_cv',
    'PengRobinsonParams',
    
    # Simulation
    'TankConfig',
    'FillConfig',
    'SimulationResult',
    'run_simulation',
    'PRESET_CONFIGS',
    
    # Monte Carlo
    'UncertaintyConfig',
    'MonteCarloResult',
    'run_monte_carlo',
    'sensitivity_analysis',
    
    # Constants
    'SAE_T_MAX',
    'SAE_T_MIN',
]
