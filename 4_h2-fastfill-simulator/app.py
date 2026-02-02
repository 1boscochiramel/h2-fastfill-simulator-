"""
H2 Fast-Fill Thermal Simulator - Streamlit Web Application
==========================================================

Interactive web interface for hydrogen fast-fill thermal analysis
with Monte Carlo reliability assessment.

Run with: streamlit run app.py

Author: Bosco Chiramel
"""

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Import simulation modules
from src import (
    TankConfig, FillConfig, UncertaintyConfig,
    run_simulation, run_monte_carlo,
    PRESET_CONFIGS, SAE_T_MAX
)


# =============================================================================
# PAGE CONFIGURATION
# =============================================================================

st.set_page_config(
    page_title="H2 Fast-Fill Simulator",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =============================================================================
# CUSTOM STYLING
# =============================================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;700&family=Space+Grotesk:wght@400;700&display=swap');

.stApp {
    background: linear-gradient(135deg, #0a0a0f 0%, #1a1a2e 50%, #16213e 100%);
}

h1, h2, h3 {
    font-family: 'Space Grotesk', sans-serif !important;
    color: #4ECDC4 !important;
}

.stMetric {
    background: rgba(78, 205, 196, 0.1);
    border: 1px solid rgba(78, 205, 196, 0.3);
    border-radius: 10px;
    padding: 15px;
}

.stMetric label {
    color: #888 !important;
}

.stMetric [data-testid="stMetricValue"] {
    color: #4ECDC4 !important;
    font-family: 'JetBrains Mono', monospace !important;
}

.compliance-pass {
    background: linear-gradient(135deg, rgba(46, 204, 113, 0.2), rgba(46, 204, 113, 0.1));
    border: 2px solid #2ECC71;
    border-radius: 15px;
    padding: 20px;
    text-align: center;
}

.compliance-fail {
    background: linear-gradient(135deg, rgba(231, 76, 60, 0.2), rgba(231, 76, 60, 0.1));
    border: 2px solid #E74C3C;
    border-radius: 15px;
    padding: 20px;
    text-align: center;
}

.info-box {
    background: rgba(69, 183, 209, 0.1);
    border-left: 4px solid #45B7D1;
    padding: 15px;
    margin: 10px 0;
    border-radius: 0 10px 10px 0;
}

div[data-testid="stSidebar"] {
    background: rgba(10, 10, 15, 0.95);
}
</style>
""", unsafe_allow_html=True)


# =============================================================================
# PLOTTING FUNCTIONS
# =============================================================================

def create_temperature_plot(result):
    """Create temperature evolution plot."""
    fig = make_subplots(
        rows=2, cols=1,
        subplot_titles=('Temperature Evolution', 'Pressure Profile'),
        vertical_spacing=0.15
    )
    
    # Temperature plot
    fig.add_trace(
        go.Scatter(
            x=result.time, y=result.T_gas_C,
            name='Gas Temperature',
            line=dict(color='#FF6B6B', width=2.5)
        ),
        row=1, col=1
    )
    
    fig.add_trace(
        go.Scatter(
            x=result.time, y=result.T_wall_C,
            name='Wall Temperature',
            line=dict(color='#4ECDC4', width=2.5)
        ),
        row=1, col=1
    )
    
    # SAE J2601 limit
    fig.add_hline(
        y=SAE_T_MAX, line_dash="dash", line_color="#FF0000",
        annotation_text=f"SAE J2601 Limit ({SAE_T_MAX}°C)",
        row=1, col=1
    )
    
    # Pressure plot
    fig.add_trace(
        go.Scatter(
            x=result.time, y=result.pressure_MPa,
            name='Pressure',
            line=dict(color='#45B7D1', width=2.5)
        ),
        row=2, col=1
    )
    
    fig.update_xaxes(title_text="Time [s]", row=2, col=1)
    fig.update_yaxes(title_text="Temperature [°C]", row=1, col=1)
    fig.update_yaxes(title_text="Pressure [MPa]", row=2, col=1)
    
    fig.update_layout(
        height=600,
        template='plotly_dark',
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(20,20,30,0.8)',
        font=dict(family="JetBrains Mono, monospace", size=12),
        legend=dict(orientation="h", yanchor="bottom", y=1.02)
    )
    
    return fig


def create_monte_carlo_plot(mc_result):
    """Create Monte Carlo results visualization."""
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=(
            f'Peak Temperature Distribution (N={mc_result.n_valid})',
            'SAE J2601 Compliance'
        )
    )
    
    # Histogram of peak temperatures
    fig.add_trace(
        go.Histogram(
            x=mc_result.T_max_samples,
            nbinsx=30,
            name='Peak T Distribution',
            marker_color='#FF6B6B',
            opacity=0.7
        ),
        row=1, col=1
    )
    
    # Add limit and mean lines
    fig.add_vline(x=SAE_T_MAX, line_dash="dash", line_color="#FF0000", row=1, col=1)
    fig.add_vline(x=mc_result.T_max_mean, line_dash="dot", line_color="#4ECDC4", row=1, col=1)
    
    # Compliance pie chart
    compliant = int(np.sum(mc_result.compliance_samples))
    non_compliant = mc_result.n_valid - compliant
    
    fig.add_trace(
        go.Pie(
            labels=['Compliant', 'Non-Compliant'],
            values=[compliant, non_compliant],
            marker_colors=['#2ECC71', '#E74C3C'],
            hole=0.4,
            textinfo='percent+label'
        ),
        row=1, col=2
    )
    
    fig.update_xaxes(title_text="Peak Temperature [°C]", row=1, col=1)
    fig.update_yaxes(title_text="Count", row=1, col=1)
    
    fig.update_layout(
        height=400,
        template='plotly_dark',
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(20,20,30,0.8)',
        font=dict(family="JetBrains Mono, monospace", size=12),
        showlegend=False
    )
    
    return fig


# =============================================================================
# MAIN APPLICATION
# =============================================================================

def main():
    # Header
    st.markdown("""
    # ⚡ H2 Fast-Fill Thermal Simulator
    ### Multi-fidelity simulation for hydrogen refueling validation
    """)
    
    st.markdown("""
    <div class="info-box">
    <b>Based on:</b> Chiramel, B. (2025). Multi-fidelity thermal simulation framework for hydrogen 
    fast-fill operations in Type IV composite tanks with Monte Carlo reliability analysis.<br>
    <b>Standards:</b> SAE J2601 Protocol | <b>EOS:</b> Peng-Robinson | <b>Analysis:</b> Monte Carlo (N=500)
    </div>
    """, unsafe_allow_html=True)
    
    # -------------------------------------------------------------------------
    # SIDEBAR - Input Parameters
    # -------------------------------------------------------------------------
    with st.sidebar:
        st.markdown("## 🎛️ Simulation Parameters")
        
        # Configuration presets
        st.markdown("### Quick Presets")
        preset = st.selectbox(
            "Heat Transfer Configuration",
            ["Baseline (hA=210 W/K)", "Enhanced (hA=540 W/K)", "SuperStack (hA=1020 W/K)", "Custom"],
            index=2
        )
        
        preset_map = {
            "Baseline (hA=210 W/K)": 175,
            "Enhanced (hA=540 W/K)": 450,
            "SuperStack (hA=1020 W/K)": 850,
        }
        
        st.markdown("### Tank Configuration")
        tank_volume = st.slider("Tank Volume [L]", 50, 200, 125, 5)
        tank_area = st.slider("Internal Surface Area [m²]", 0.5, 2.5, 1.2, 0.1)
        
        if preset != "Custom":
            h_conv = preset_map[preset]
            st.info(f"h_conv = {h_conv} W/m²·K (preset)")
        else:
            h_conv = st.slider("Convection Coefficient [W/m²·K]", 50, 1200, 850, 25)
        
        st.markdown("### Fill Parameters")
        P_initial = st.slider("Initial Pressure [MPa]", 1, 10, 2, 1)
        P_final = st.slider("Final Pressure [MPa]", 35.0, 87.5, 70.0, 2.5)
        T_inlet = st.slider("Inlet Temperature [°C]", -40, 0, -20, 5)
        T_ambient = st.slider("Ambient Temperature [°C]", 10, 45, 25, 5)
        fill_time = st.slider("Fill Time [s]", 120, 600, 300, 30)
        
        st.markdown("### Monte Carlo Settings")
        n_samples = st.slider("Number of Samples", 100, 1000, 500, 100)
        run_mc = st.checkbox("Run Monte Carlo Analysis", value=True)
    
    # -------------------------------------------------------------------------
    # CREATE CONFIGURATIONS
    # -------------------------------------------------------------------------
    tank = TankConfig(
        volume=tank_volume / 1000,
        h_conv=h_conv,
        area_internal=tank_area
    )
    
    fill = FillConfig(
        P_initial=P_initial * 1e6,
        P_final=P_final * 1e6,
        T_inlet=T_inlet + 273.15,
        T_ambient=T_ambient + 273.15,
        fill_time=fill_time
    )
    
    # -------------------------------------------------------------------------
    # DETERMINISTIC SIMULATION
    # -------------------------------------------------------------------------
    st.markdown("---")
    st.markdown("## 📊 Deterministic Simulation Results")
    
    with st.spinner("Running thermal simulation..."):
        result = run_simulation(tank=tank, fill=fill)
    
    # Key metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        delta = result.T_max_C - SAE_T_MAX
        st.metric(
            "Peak Temperature",
            f"{result.T_max_C:.1f}°C",
            f"{delta:+.1f}°C from limit"
        )
    
    with col2:
        st.metric("Final Temperature", f"{result.T_final_C:.1f}°C")
    
    with col3:
        st.metric("H₂ Mass Filled", f"{result.mass_final:.2f} kg")
    
    with col4:
        st.metric(
            "SAE J2601",
            "✅ PASS" if result.is_compliant() else "❌ FAIL"
        )
    
    # Temperature plot
    fig_temp = create_temperature_plot(result)
    st.plotly_chart(fig_temp, use_container_width=True)
    
    # -------------------------------------------------------------------------
    # MONTE CARLO ANALYSIS
    # -------------------------------------------------------------------------
    if run_mc:
        st.markdown("---")
        st.markdown("## 🎲 Monte Carlo Reliability Analysis")
        
        uncertainty = UncertaintyConfig(
            h_conv_mean=h_conv,
            h_conv_std=h_conv * 0.1,
            T_inlet_mean=T_inlet + 273.15,
            T_ambient_mean=T_ambient + 273.15,
            fill_time_mean=fill_time
        )
        
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        def update_progress(current, total):
            progress_bar.progress(current / total)
            status_text.text(f"Monte Carlo: {current}/{total} samples")
        
        mc_result = run_monte_carlo(
            n_samples=n_samples,
            base_tank=tank,
            base_fill=fill,
            uncertainty=uncertainty,
            progress_callback=update_progress
        )
        
        progress_bar.empty()
        status_text.empty()
        
        # Monte Carlo metrics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric(
                "Mean Peak Temp",
                f"{mc_result.T_max_mean:.1f}°C",
                f"±{mc_result.T_max_std:.1f}°C"
            )
        
        with col2:
            st.metric("P95 Peak Temp", f"{mc_result.T_max_P95:.1f}°C")
        
        with col3:
            st.metric("Reliability", f"{mc_result.reliability:.1f}%")
        
        with col4:
            st.metric("Safety Margin", f"{mc_result.margin_P95:+.1f}°C")
        
        # Monte Carlo plots
        fig_mc = create_monte_carlo_plot(mc_result)
        st.plotly_chart(fig_mc, use_container_width=True)
        
        # Compliance verdict
        if mc_result.reliability >= 99.0:
            st.markdown(f"""
            <div class="compliance-pass">
                <h2>✅ SAE J2601 COMPLIANT</h2>
                <p>Configuration achieves {mc_result.reliability:.1f}% reliability with {mc_result.margin_P95:.1f}°C safety margin</p>
                <p><b>RECOMMENDATION:</b> Proceed with deployment - pre-cooling may be reduced</p>
            </div>
            """, unsafe_allow_html=True)
        elif mc_result.reliability >= 95.0:
            st.markdown(f"""
            <div class="compliance-pass">
                <h2>⚠️ MARGINALLY COMPLIANT</h2>
                <p>Configuration achieves {mc_result.reliability:.1f}% reliability - within acceptable range</p>
                <p><b>RECOMMENDATION:</b> Consider enhanced heat transfer or longer fill time</p>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="compliance-fail">
                <h2>❌ NON-COMPLIANT</h2>
                <p>Configuration achieves only {mc_result.reliability:.1f}% reliability - below 95% threshold</p>
                <p><b>RECOMMENDATION:</b> Increase pre-cooling or improve heat transfer</p>
            </div>
            """, unsafe_allow_html=True)
        
        # Detailed statistics
        with st.expander("📈 Detailed Monte Carlo Statistics"):
            stats_df = pd.DataFrame({
                'Statistic': ['Mean', 'Std Dev', 'P5', 'P50 (Median)', 'P95', 'Min', 'Max'],
                'Peak Temperature [°C]': [
                    f"{mc_result.T_max_mean:.2f}",
                    f"{mc_result.T_max_std:.2f}",
                    f"{mc_result.T_max_P5:.2f}",
                    f"{mc_result.T_max_P50:.2f}",
                    f"{mc_result.T_max_P95:.2f}",
                    f"{mc_result.T_max_min:.2f}",
                    f"{mc_result.T_max_max:.2f}"
                ]
            })
            st.dataframe(stats_df, hide_index=True, use_container_width=True)
    
    # -------------------------------------------------------------------------
    # TECHNICAL DETAILS
    # -------------------------------------------------------------------------
    with st.expander("🔬 Technical Details & Equations"):
        st.markdown("""
        ### Peng-Robinson Equation of State
        
        The compressibility factor Z is obtained by solving:
        
        $$Z^3 - (1-B)Z^2 + (A-3B^2-2B)Z - (AB-B^2-B^3) = 0$$
        
        where $A = \\frac{a\\alpha P}{R^2T^2}$ and $B = \\frac{bP}{RT}$
        
        For hydrogen: $T_c = 33.145$ K, $P_c = 1.293$ MPa, $\\omega = -0.216$
        
        ### Lumped-Parameter Thermal Model
        
        **Gas Energy Balance:**
        $$m c_v \\frac{dT_g}{dt} = \\dot{m} c_p T_{in} + Q_{comp} - hA(T_g - T_w) - c_v T_g \\dot{m}$$
        
        **Wall Energy Balance:**
        $$C_w \\frac{dT_w}{dt} = hA(T_g - T_w) - UA(T_w - T_{amb})$$
        
        ### SAE J2601 Compliance Criteria
        
        - Maximum gas temperature: **85°C**
        - Minimum pre-cooling temperature: **-40°C**
        - Target fill time: **3-5 minutes** for light-duty vehicles
        """)
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #666; font-size: 12px;">
    H2 Fast-Fill Thermal Simulator v1.0 | Based on Chiramel (2025) | 
    Peng-Robinson EOS + Monte Carlo Analysis | SAE J2601 Compliant
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
