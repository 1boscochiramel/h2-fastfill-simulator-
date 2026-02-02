"""Tests for H2 FastFill Simulator."""
import pytest
import sys
sys.path.insert(0, '..')
from src.thermodynamics import peng_robinson_z, hydrogen_properties
from src.simulation import run_simulation
from src.monte_carlo import run_monte_carlo

def test_peng_robinson_ideal():
    """PR EOS approaches ideal gas at low pressure."""
    Z = peng_robinson_z(T=298, P=0.1)
    assert 0.98 < Z < 1.02

def test_peng_robinson_high_pressure():
    """PR EOS shows deviation at high pressure."""
    Z = peng_robinson_z(T=298, P=70)
    assert Z > 1.1

def test_hydrogen_properties():
    """Test hydrogen property calculations."""
    props = hydrogen_properties(T=300, P=35)
    assert props['density'] > 0
    assert props['cp'] > 0

def test_simulation_runs():
    """Test simulation completes without error."""
    result = run_simulation(P_final_MPa=35, fill_time_s=180)
    assert result is not None
    assert hasattr(result, 'T_max_C')

def test_simulation_temperature_limit():
    """Test temperature stays reasonable."""
    result = run_simulation(P_final_MPa=35, T_inlet_C=-20)
    assert result.T_max_C < 120  # Physical upper bound

def test_monte_carlo_reliability():
    """Test Monte Carlo returns valid probability."""
    mc = run_monte_carlo(n_samples=50)
    assert 0 <= mc.reliability <= 100

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
