# H2 Fast-Fill Thermal Simulator ⚡

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://h2-fastfill-simulator.streamlit.app)
![Python](https://img.shields.io/badge/Python-3.10+-blue)
![SAE J2601](https://img.shields.io/badge/SAE-J2601-green)
![License](https://img.shields.io/badge/License-MIT-yellow)

Multi-fidelity simulation framework for hydrogen fast-fill operations in Type IV composite tanks with Monte Carlo reliability analysis.

![Demo Screenshot](docs/screenshot.png)

## 🎯 Overview

This tool simulates the thermal behavior during hydrogen fast-fill operations at refueling stations, enabling engineers to:

- **Validate SAE J2601 compliance** (85°C temperature limit)
- **Optimize pre-cooling requirements** (reduce -40°C to -20°C infrastructure costs)
- **Quantify reliability** under parameter uncertainty using Monte Carlo analysis

## 🔬 Scientific Foundation

Based on: **Chiramel, B. (2025). Multi-fidelity thermal simulation framework for hydrogen fast-fill operations in Type IV composite tanks with Monte Carlo reliability analysis.**

### Key Equations

**Peng-Robinson Equation of State:**
```
Z³ - (1-B)Z² + (A-3B²-2B)Z - (AB-B²-B³) = 0
```

**Lumped-Parameter Thermal Model:**
```
m·cv·(dTg/dt) = ṁ·cp·Tin + Qcomp - hA(Tg-Tw) - cv·Tg·ṁ
Cw·(dTw/dt) = hA(Tg-Tw) - UA(Tw-Tamb)
```

## ✨ Features

| Feature | Description |
|---------|-------------|
| **Peng-Robinson EOS** | Real-gas behavior for hydrogen at pressures up to 87.5 MPa |
| **ODE Thermal Model** | Coupled gas-wall energy balance with compression heating |
| **Monte Carlo Analysis** | N=500 samples for reliability quantification |
| **SAE J2601 Validation** | Automatic compliance checking against 85°C limit |
| **3 Preset Configs** | Baseline, Enhanced, SuperStack heat transfer configurations |
| **Interactive UI** | Real-time parameter adjustment with Streamlit |

## 📦 Project Structure

```
h2-fastfill-simulator/
├── app.py                  # Streamlit web application
├── requirements.txt        # Python dependencies
├── README.md              # This file
├── LICENSE                # MIT License
├── .gitignore             # Git ignore rules
├── .streamlit/
│   └── config.toml        # Streamlit configuration
└── src/
    ├── __init__.py        # Package initialization
    ├── thermodynamics.py  # Peng-Robinson EOS
    ├── simulation.py      # ODE thermal model
    └── monte_carlo.py     # Monte Carlo analysis
```

## 🚀 Quick Start

### Option 1: Run Locally

```bash
# Clone repository
git clone https://github.com/bosco-chiramel/h2-fastfill-simulator.git
cd h2-fastfill-simulator

# Install dependencies
pip install -r requirements.txt

# Run app
streamlit run app.py
```

### Option 2: Deploy to Streamlit Cloud

1. Fork this repository
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect your GitHub repo
4. Deploy!

### Option 3: Use as Python Library

```python
from src import run_simulation, run_monte_carlo, TankConfig, FillConfig

# Run single simulation
result = run_simulation()
print(f"Peak temperature: {result.T_max_C:.1f}°C")
print(f"SAE J2601 Compliant: {result.is_compliant()}")

# Run Monte Carlo analysis
mc = run_monte_carlo(n_samples=500)
print(f"Reliability: {mc.reliability:.1f}%")
print(f"P95 Temperature: {mc.T_max_P95:.1f}°C")

# Custom configuration
tank = TankConfig(h_conv=850, volume=0.150)  # 150L tank, SuperStack
fill = FillConfig.from_celsius(T_inlet_C=-20, T_ambient_C=30)
result = run_simulation(tank=tank, fill=fill)
```

## 📊 Sample Results

### Configuration Comparison

| Config | Peak T | Margin | Status |
|--------|--------|--------|--------|
| Baseline (hA=210 W/K) | 85.2°C | -0.2°C | ❌ FAIL |
| Enhanced (hA=540 W/K) | 80.8°C | +4.2°C | ✅ PASS |
| SuperStack (hA=1020 W/K) | 79.7°C | +5.3°C | ✅ PASS |

### Monte Carlo Analysis (N=500, SuperStack)

- **Mean Peak Temperature:** 79.6 ± 2.4°C
- **P95 Peak Temperature:** 83.0°C
- **Reliability:** 97.0%
- **Safety Margin:** 2.0°C

## 🔧 Parameters

### Tank Configuration

| Parameter | Default | Range | Unit | Description |
|-----------|---------|-------|------|-------------|
| `volume` | 0.125 | 0.05-0.20 | m³ | Internal volume |
| `h_conv` | 850 | 50-1200 | W/m²·K | Convection coefficient |
| `area_internal` | 1.2 | 0.5-2.5 | m² | Heat transfer surface |

### Fill Parameters

| Parameter | Default | Range | Unit | Description |
|-----------|---------|-------|------|-------------|
| `P_initial` | 2 | 1-10 | MPa | Initial pressure |
| `P_final` | 70 | 35-87.5 | MPa | Target pressure |
| `T_inlet` | -20 | -40 to 0 | °C | Pre-cooling temperature |
| `T_ambient` | 25 | 10-45 | °C | Ambient temperature |
| `fill_time` | 300 | 120-600 | s | Fill duration |

## 📈 API Reference

### `run_simulation(tank, fill)`

Run deterministic thermal simulation.

**Returns:** `SimulationResult` with:
- `T_gas_C`: Gas temperature time series [°C]
- `T_max_C`: Peak temperature [°C]
- `is_compliant()`: SAE J2601 compliance check
- `safety_margin()`: Margin from 85°C limit

### `run_monte_carlo(n_samples, base_tank, base_fill, uncertainty)`

Run Monte Carlo reliability analysis.

**Returns:** `MonteCarloResult` with:
- `reliability`: Compliance probability [%]
- `T_max_P95`: 95th percentile peak temperature
- `margin_P95`: Safety margin at P95
- `summary()`: Text summary of results

## 💡 For Hart Energy Application

> "Beyond publishing research, I developed an open-source **H2 Fast-Fill Thermal Simulator** that enables hydrogen station developers to validate SAE J2601 compliance using Monte Carlo reliability analysis. The tool implements Peng-Robinson equation of state and demonstrates that enhanced heat transfer configurations can eliminate $XX million in pre-cooling infrastructure costs while maintaining 97%+ compliance probability."

## 📄 Citation

```bibtex
@article{chiramel2025h2fastfill,
  title={Multi-fidelity thermal simulation framework for hydrogen fast-fill 
         operations in Type IV composite tanks with Monte Carlo reliability analysis},
  author={Chiramel, Bosco},
  journal={TBD},
  year={2025}
}
```

## 📜 License

MIT License - see [LICENSE](LICENSE) for details.

## 🤝 Contributing

Contributions welcome! Please:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

---

**Built with ❤️ for India's National Hydrogen Mission**
