"""
Thermodynamic models for hydrogen at high pressure.
Implements Peng-Robinson Equation of State for real-gas behavior.

Reference: Peng, D.Y., Robinson, D.B. (1976). A New Two-Constant Equation of State.
           Ind. Eng. Chem. Fundamen., 15(1), 59-64.
"""

import numpy as np
from dataclasses import dataclass

# =============================================================================
# CONSTANTS
# =============================================================================

# Hydrogen critical properties
H2_TC = 33.145      # Critical temperature [K]
H2_PC = 1.293e6     # Critical pressure [Pa]
H2_OMEGA = -0.216   # Acentric factor [-]

# Universal constants
R_GAS = 8.314       # Universal gas constant [J/mol·K]
M_H2 = 2.016e-3     # Molar mass of H2 [kg/mol]


# =============================================================================
# PENG-ROBINSON EQUATION OF STATE
# =============================================================================

@dataclass
class PengRobinsonParams:
    """Peng-Robinson EOS parameters for hydrogen."""
    Tc: float = H2_TC
    Pc: float = H2_PC
    omega: float = H2_OMEGA
    
    @property
    def a(self) -> float:
        """Attraction parameter [Pa·m⁶/mol²]"""
        return 0.45724 * (R_GAS**2 * self.Tc**2) / self.Pc
    
    @property
    def b(self) -> float:
        """Co-volume parameter [m³/mol]"""
        return 0.07780 * R_GAS * self.Tc / self.Pc
    
    @property
    def kappa(self) -> float:
        """Temperature-dependent parameter"""
        return 0.37464 + 1.54226 * self.omega - 0.26992 * self.omega**2


def peng_robinson_z(T: float, P: float, params: PengRobinsonParams = None) -> float:
    """
    Calculate compressibility factor Z using Peng-Robinson EOS.
    
    Solves the cubic equation:
        Z³ - (1-B)Z² + (A-3B²-2B)Z - (AB-B²-B³) = 0
    
    Args:
        T: Temperature [K]
        P: Pressure [Pa]
        params: Peng-Robinson parameters (default: hydrogen)
    
    Returns:
        Z: Compressibility factor [-] (vapor phase root)
    
    Example:
        >>> Z = peng_robinson_z(300, 35e6)  # 300K, 35 MPa
        >>> print(f"Z = {Z:.4f}")
        Z = 1.1649
    """
    if params is None:
        params = PengRobinsonParams()
    
    # Temperature-dependent alpha function
    Tr = T / params.Tc
    alpha = (1 + params.kappa * (1 - np.sqrt(Tr)))**2
    
    # Dimensionless parameters
    A = params.a * alpha * P / (R_GAS**2 * T**2)
    B = params.b * P / (R_GAS * T)
    
    # Cubic equation coefficients: Z³ + c2·Z² + c1·Z + c0 = 0
    c2 = -(1 - B)
    c1 = A - 3*B**2 - 2*B
    c0 = -(A*B - B**2 - B**3)
    
    # Solve cubic equation
    coeffs = [1, c2, c1, c0]
    roots = np.roots(coeffs)
    
    # Select real, positive root (vapor phase = largest real root)
    real_roots = roots[np.isreal(roots)].real
    positive_roots = real_roots[real_roots > 0]
    
    if len(positive_roots) == 0:
        return 1.0  # Fallback to ideal gas
    
    return float(np.max(positive_roots))


def hydrogen_density(T: float, P: float) -> float:
    """
    Calculate hydrogen density using Peng-Robinson EOS.
    
    Args:
        T: Temperature [K]
        P: Pressure [Pa]
    
    Returns:
        rho: Density [kg/m³]
    """
    Z = peng_robinson_z(T, P)
    return P * M_H2 / (Z * R_GAS * T)


def hydrogen_cp(T: float) -> float:
    """
    Specific heat capacity of hydrogen at constant pressure.
    
    Uses NASA polynomial fit valid for 200-500 K.
    
    Args:
        T: Temperature [K]
    
    Returns:
        cp: Specific heat capacity [J/kg·K]
    """
    # NASA polynomial coefficients for H2
    cp_molar = R_GAS * (3.298 + 0.825e-3*T + 0.208e-5*T**2)  # J/mol·K
    return cp_molar / M_H2  # J/kg·K


def hydrogen_cv(T: float, P: float) -> float:
    """
    Specific heat capacity of hydrogen at constant volume.
    
    Args:
        T: Temperature [K]
        P: Pressure [Pa]
    
    Returns:
        cv: Specific heat capacity [J/kg·K]
    """
    Z = peng_robinson_z(T, P)
    cp = hydrogen_cp(T)
    # cv = cp - R/M for ideal gas, corrected by Z
    return cp - R_GAS / (M_H2 * Z)


# =============================================================================
# VALIDATION
# =============================================================================

if __name__ == "__main__":
    print("Peng-Robinson EOS Validation for Hydrogen")
    print("=" * 50)
    
    test_cases = [
        (300, 10e6, "Room temp, 10 MPa"),
        (300, 35e6, "Room temp, 35 MPa"),
        (300, 70e6, "Room temp, 70 MPa"),
        (253, 35e6, "-20°C, 35 MPa"),
        (233, 70e6, "-40°C, 70 MPa"),
    ]
    
    print(f"{'Condition':<25} {'Z [-]':<10} {'ρ [kg/m³]':<12} {'cp [kJ/kg·K]'}")
    print("-" * 60)
    
    for T, P, desc in test_cases:
        Z = peng_robinson_z(T, P)
        rho = hydrogen_density(T, P)
        cp = hydrogen_cp(T) / 1000
        print(f"{desc:<25} {Z:<10.4f} {rho:<12.2f} {cp:.2f}")
