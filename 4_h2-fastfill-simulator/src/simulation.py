"""
Thermal simulation for hydrogen fast-fill operations.
Implements lumped-parameter ODE model for Type IV composite tanks.

Reference: Chiramel, B. (2025). Multi-fidelity thermal simulation framework for 
           hydrogen fast-fill operations in Type IV composite tanks.
"""

import numpy as np
from scipy.integrate import solve_ivp
from dataclasses import dataclass, field
from typing import Dict, Optional, Callable

from .thermodynamics import (
    peng_robinson_z, hydrogen_density, hydrogen_cp, hydrogen_cv,
    R_GAS, M_H2
)


# =============================================================================
# CONFIGURATION DATACLASSES
# =============================================================================

@dataclass
class TankConfig:
    """
    Type IV composite pressure vessel configuration.
    
    Attributes:
        volume: Internal volume [m³]
        mass_wall: Wall mass [kg]
        cp_wall: Wall specific heat [J/kg·K]
        h_conv: Internal convection coefficient [W/m²·K]
        area_internal: Internal heat transfer surface area [m²]
        U_external: External heat transfer coefficient [W/m²·K]
        area_external: External surface area [m²]
    """
    volume: float = 0.125          # 125 L typical for passenger vehicle
    mass_wall: float = 25.0        # kg
    cp_wall: float = 1200.0        # J/kg·K (composite)
    h_conv: float = 850.0          # W/m²·K (SuperStack config)
    area_internal: float = 1.2     # m²
    U_external: float = 25.0       # W/m²·K
    area_external: float = 1.5     # m²
    
    @property
    def hA(self) -> float:
        """Internal heat transfer coefficient × area [W/K]"""
        return self.h_conv * self.area_internal
    
    @property
    def UA(self) -> float:
        """External heat transfer coefficient × area [W/K]"""
        return self.U_external * self.area_external
    
    @property
    def C_wall(self) -> float:
        """Wall thermal capacitance [J/K]"""
        return self.mass_wall * self.cp_wall


@dataclass
class FillConfig:
    """
    Fast-fill operation parameters.
    
    Attributes:
        P_initial: Initial tank pressure [Pa]
        P_final: Target final pressure [Pa]
        T_inlet: Hydrogen inlet temperature [K]
        T_ambient: Ambient temperature [K]
        fill_time: Target fill duration [s]
    """
    P_initial: float = 2e6         # 2 MPa
    P_final: float = 70e6          # 70 MPa (Type IV max)
    T_inlet: float = 253.15        # -20°C (pre-cooled)
    T_ambient: float = 298.15      # 25°C
    fill_time: float = 300.0       # 5 minutes
    
    @classmethod
    def from_celsius(cls, T_inlet_C: float = -20, T_ambient_C: float = 25, **kwargs):
        """Create config with temperatures in Celsius."""
        return cls(
            T_inlet=T_inlet_C + 273.15,
            T_ambient=T_ambient_C + 273.15,
            **kwargs
        )


# =============================================================================
# PREDEFINED CONFIGURATIONS
# =============================================================================

PRESET_CONFIGS = {
    "baseline": TankConfig(h_conv=175),      # hA ≈ 210 W/K
    "enhanced": TankConfig(h_conv=450),      # hA ≈ 540 W/K
    "superstack": TankConfig(h_conv=850),    # hA ≈ 1020 W/K
}


# =============================================================================
# PRESSURE PROFILE
# =============================================================================

def pressure_ramp(t: float, config: FillConfig) -> float:
    """
    Linear pressure ramp profile following SAE J2601.
    
    Args:
        t: Time [s]
        config: Fill configuration
    
    Returns:
        P: Pressure [Pa]
    """
    if t <= 0:
        return config.P_initial
    elif t >= config.fill_time:
        return config.P_final
    else:
        return config.P_initial + (config.P_final - config.P_initial) * (t / config.fill_time)


def mass_flow_rate(t: float, T_gas: float, tank: TankConfig, fill: FillConfig) -> float:
    """
    Calculate instantaneous mass flow rate.
    
    Derived from dP/dt and equation of state.
    
    Args:
        t: Time [s]
        T_gas: Current gas temperature [K]
        tank: Tank configuration
        fill: Fill configuration
    
    Returns:
        m_dot: Mass flow rate [kg/s]
    """
    P = pressure_ramp(t, fill)
    dP_dt = (fill.P_final - fill.P_initial) / fill.fill_time
    
    Z = peng_robinson_z(T_gas, P)
    drho_dP = M_H2 / (Z * R_GAS * T_gas)
    
    return tank.volume * drho_dP * dP_dt


# =============================================================================
# ODE SYSTEM
# =============================================================================

def thermal_ode(t: float, y: np.ndarray, tank: TankConfig, fill: FillConfig) -> np.ndarray:
    """
    Coupled ODE system for lumped-parameter thermal model.
    
    State vector: y = [T_gas, T_wall, mass]
    
    Equations (Chiramel, 2025):
        m·cv·(dTg/dt) = ṁ·cp·Tin + Qcomp - hA(Tg-Tw) - cv·Tg·ṁ
        Cw·(dTw/dt) = hA(Tg-Tw) - UA(Tw-Tamb)
        dm/dt = ṁ
    
    Args:
        t: Time [s]
        y: State vector [T_gas, T_wall, mass]
        tank: Tank configuration
        fill: Fill configuration
    
    Returns:
        dydt: State derivatives
    """
    T_gas, T_wall, mass = y
    
    # Current conditions
    P = pressure_ramp(t, fill)
    m_dot = mass_flow_rate(t, T_gas, tank, fill)
    
    # Thermodynamic properties
    cv = hydrogen_cv(T_gas, P)
    cp = hydrogen_cp(T_gas)
    
    # Compression heating (approximation: ~30% of compression work)
    Z = peng_robinson_z(T_gas, P)
    Q_comp = m_dot * R_GAS * T_gas / (M_H2 * Z) * 0.3
    
    # Gas energy balance
    if mass > 0.01:
        dTg_dt = (
            m_dot * cp * fill.T_inlet 
            + Q_comp 
            - tank.hA * (T_gas - T_wall) 
            - cv * T_gas * m_dot
        ) / (mass * cv)
    else:
        dTg_dt = 0
    
    # Wall energy balance
    dTw_dt = (tank.hA * (T_gas - T_wall) - tank.UA * (T_wall - fill.T_ambient)) / tank.C_wall
    
    # Mass balance
    dm_dt = m_dot
    
    return np.array([dTg_dt, dTw_dt, dm_dt])


# =============================================================================
# SIMULATION RUNNER
# =============================================================================

@dataclass
class SimulationResult:
    """Container for simulation results."""
    time: np.ndarray
    T_gas_K: np.ndarray
    T_wall_K: np.ndarray
    mass: np.ndarray
    pressure: np.ndarray
    
    # Derived properties
    T_gas_C: np.ndarray = field(init=False)
    T_wall_C: np.ndarray = field(init=False)
    pressure_MPa: np.ndarray = field(init=False)
    T_max_C: float = field(init=False)
    T_final_C: float = field(init=False)
    mass_final: float = field(init=False)
    
    def __post_init__(self):
        self.T_gas_C = self.T_gas_K - 273.15
        self.T_wall_C = self.T_wall_K - 273.15
        self.pressure_MPa = self.pressure / 1e6
        self.T_max_C = float(np.max(self.T_gas_C))
        self.T_final_C = float(self.T_gas_C[-1])
        self.mass_final = float(self.mass[-1])
    
    def is_compliant(self, limit: float = 85.0) -> bool:
        """Check SAE J2601 compliance."""
        return self.T_max_C <= limit
    
    def safety_margin(self, limit: float = 85.0) -> float:
        """Calculate safety margin from limit [°C]."""
        return limit - self.T_max_C


def run_simulation(
    tank: TankConfig = None,
    fill: FillConfig = None,
    n_points: int = 301,
    method: str = 'RK45'
) -> SimulationResult:
    """
    Run thermal simulation for hydrogen fast-fill operation.
    
    Args:
        tank: Tank configuration (default: SuperStack)
        fill: Fill configuration (default: standard)
        n_points: Number of output time points
        method: ODE solver method
    
    Returns:
        SimulationResult with time series data
    
    Example:
        >>> result = run_simulation()
        >>> print(f"Peak temp: {result.T_max_C:.1f}°C")
        >>> print(f"Compliant: {result.is_compliant()}")
    """
    if tank is None:
        tank = TankConfig()
    if fill is None:
        fill = FillConfig()
    
    # Time evaluation points
    t_eval = np.linspace(0, fill.fill_time, n_points)
    
    # Initial conditions
    T_gas_0 = fill.T_ambient
    T_wall_0 = fill.T_ambient
    rho_0 = hydrogen_density(T_gas_0, fill.P_initial)
    mass_0 = rho_0 * tank.volume
    
    y0 = np.array([T_gas_0, T_wall_0, mass_0])
    
    # Solve ODE system
    sol = solve_ivp(
        thermal_ode,
        [0, fill.fill_time],
        y0,
        args=(tank, fill),
        method=method,
        t_eval=t_eval,
        max_step=1.0
    )
    
    # Calculate pressure at each time point
    pressure = np.array([pressure_ramp(t, fill) for t in sol.t])
    
    return SimulationResult(
        time=sol.t,
        T_gas_K=sol.y[0],
        T_wall_K=sol.y[1],
        mass=sol.y[2],
        pressure=pressure
    )


# =============================================================================
# VALIDATION
# =============================================================================

if __name__ == "__main__":
    print("H2 Fast-Fill Thermal Simulation")
    print("=" * 50)
    
    for name, tank in PRESET_CONFIGS.items():
        result = run_simulation(tank=tank)
        status = "✓ PASS" if result.is_compliant() else "✗ FAIL"
        print(f"{name.capitalize():<12} | Peak: {result.T_max_C:5.1f}°C | "
              f"Margin: {result.safety_margin():+5.1f}°C | {status}")
