"""Hybrid PPL + Entropy PPL families.

HybPPLModel / HybPPLDDModel / Hyb2L / Hyb2C / Hyb2B / Hyb4D subclass LPPLModel.
HybPPLConfigModel + EntropyPPLModel + EPPLConfigModel use _ShrinkingBandsMixin
directly. Kept together because they share the same dispatch pattern and often
co-vary in development.
"""

import copy

import numpy as np

from btc_core._helpers import _lazy_norm, _DEFAULT_QS
from btc_core._base import _ShrinkingBandsMixin
from btc_core._lppl import LPPLModel
from time_basis import T_MIN


class HybPPLModel(LPPLModel):
    """Hybrid Log+Linear PPL: log-periodic damped + linear-periodic undamped.

    Fits: log10(price) = A + B*log10(t) + C1*t^(-D)*cos(ω_log*ln(t)+φ1)
                       + C2*cos(ω_cal*t+φ2)

    Combines LPPL's log-periodic damped oscillation (captures early-Bitcoin
    self-similarity) with a linear-periodic undamped term (captures the
    halving cycle). 9 parameters — same count as LPPL₂.

    _W is the log-time angular frequency (like LPPL).
    _W2 is the calendar angular frequency in rad/yr (like LinPPL).
    """
    name = "HybPPL"
    short_name = "hybppl"
    legend_name = "HybPPL"
    dash_style = "dashdot"

    # Fitted parameters (will be overwritten by fit_hybppl.py --update)
    _A   = -1.151212  
    _B   =                                         5.058146  
    _C   =                                         0.691425  
    _W   =                                         7.435552  
    _PHI =                                         1.443424  
    _D   =                                         0.712190  
    _C2  =                                         0.230668  
    _W2  =                                         1.733487  
    _PHI2 = -1.934063  

    def _lppl_log10(self, t):
        """Evaluate hybrid model: log-periodic damped + linear-periodic undamped."""
        t = np.asarray(t, float)
        t_safe = np.maximum(t, 0.1)
        damped = self._C * t_safe ** (-self._D) * np.cos(self._W * np.log(t_safe) + self._PHI)
        undamped = self._C2 * np.cos(self._W2 * t_safe + self._PHI2)
        return self._A + self._B * np.log10(t_safe) + damped + undamped

    component_names = [
        "A (constant)",
        "B\u00b7log\u2081\u2080(t)",
        "damped log osc (\u03c9_log)",
        "undamped cal osc (\u03c9_cal)",
    ]
    formula_log10_latex = (
        r"A + B \log_{10}(t) + C_1 t^{-D} \cos(\omega_{\text{log}} \ln t + \varphi_1)"
        r" + C_2 \cos(\omega_{\text{cal}} t + \varphi_2)"
    )
    formula_product_latex = (
        r"10^A \cdot t^B"
        r" \cdot 10^{\,C_1 t^{-D} \cos(\omega_{\text{log}} \ln t + \varphi_1)}"
        r" \cdot 10^{\,C_2 \cos(\omega_{\text{cal}} t + \varphi_2)}"
    )
    component_details = {
        "A (constant)":           ("A",                         [("A", "_A")]),
        "B\u00b7log\u2081\u2080(t)": ("B\u00b7log\u2081\u2080(t)", [("B", "_B")]),
        "damped log osc (\u03c9_log)": (
            "C\u2081\u00b7t^(-D)\u00b7cos(\u03c9_log\u00b7ln(t)+\u03c6\u2081)",
            [("C\u2081", "_C"), ("D", "_D"),
             ("\u03c9_log", "_W"), ("\u03c6\u2081", "_PHI")]),
        "undamped cal osc (\u03c9_cal)": (
            "C\u2082\u00b7cos(\u03c9_cal\u00b7t+\u03c6\u2082)",
            [("C\u2082", "_C2"), ("\u03c9_cal", "_W2"),
             ("\u03c6\u2082", "_PHI2")]),
    }

    def components(self, t):
        """Hybrid: log-periodic damped + linear-periodic undamped."""
        t = np.asarray(t, float)
        t_safe = np.maximum(t, 0.1)
        return {
            "A (constant)":                        np.full_like(t_safe, self._A),
            "B\u00b7log\u2081\u2080(t)":            self._B * np.log10(t_safe),
            "damped log osc (\u03c9_log)":          self._C * t_safe ** (-self._D) * np.cos(
                self._W * np.log(t_safe) + self._PHI),
            "undamped cal osc (\u03c9_cal)":        self._C2 * np.cos(
                self._W2 * t_safe + self._PHI2),
        }


class HybPPLDDModel(LPPLModel):
    """HybPPL (DD — Double Damped): both oscillators damped, non-excess.

    Fits: log10(price) = A + B*log10(t)
                       + C1*t^(-D1)*cos(W_log*ln(t) + PHI1)
                       + C2*t^(-D2)*cos(W_cal*t + PHI2)

    Like HybPPL but with an independent damping exponent on each oscillator.
    Tests whether the halving cycle is permanent (D2 near 0) or decaying.
    10 parameters — one more than HybPPL's 9.
    """
    name = "HybPPL (DD)"
    short_name = "hybppl_dd"
    legend_name = "HybPPL (DD)"
    dash_style = "dashdot"

    # Fitted parameters (will be overwritten by fit_hybppl_dd.py --update)
    _A     = -1.151264  
    _B     =                                5.058196  
    _C1    =                                0.691609  
    _W_log =                                7.435569  
    _PHI1  =                                1.443346  
    _D1    =                                0.712448  
    _C2    =                                0.231125  
    _W_cal =                                1.733490  
    _PHI2  =          -1.934045  
    _D2    =                                0.001000  

    def _lppl_log10(self, t):
        """Evaluate double-damped hybrid model."""
        t = np.asarray(t, float)
        t_safe = np.maximum(t, 0.1)
        damped_log = self._C1 * t_safe ** (-self._D1) * np.cos(
            self._W_log * np.log(t_safe) + self._PHI1)
        damped_cal = self._C2 * t_safe ** (-self._D2) * np.cos(
            self._W_cal * t_safe + self._PHI2)
        return self._A + self._B * np.log10(t_safe) + damped_log + damped_cal

    component_names = [
        "A (constant)",
        "B\u00b7log\u2081\u2080(t)",
        "damped log osc (\u03c9_log)",
        "damped cal osc (\u03c9_cal)",
    ]
    support_component_names = []
    formula_log10_latex = (
        r"A + B \log_{10}(t)"
        r" + C_1 t^{-D_1} \cos(\omega_{\text{log}} \ln t + \varphi_1)"
        r" + C_2 t^{-D_2} \cos(\omega_{\text{cal}} t + \varphi_2)"
    )
    formula_product_latex = (
        r"10^A \cdot t^B"
        r" \cdot 10^{\,C_1 t^{-D_1} \cos(\omega_{\text{log}} \ln t + \varphi_1)}"
        r" \cdot 10^{\,C_2 t^{-D_2} \cos(\omega_{\text{cal}} t + \varphi_2)}"
    )
    component_details = {
        "A (constant)":           ("A",                         [("A", "_A")]),
        "B\u00b7log\u2081\u2080(t)": ("B\u00b7log\u2081\u2080(t)", [("B", "_B")]),
        "damped log osc (\u03c9_log)": (
            "C\u2081\u00b7t^(-D\u2081)\u00b7cos(\u03c9_log\u00b7ln(t)+\u03c6\u2081)",
            [("C\u2081", "_C1"), ("D\u2081", "_D1"),
             ("\u03c9_log", "_W_log"), ("\u03c6\u2081", "_PHI1")]),
        "damped cal osc (\u03c9_cal)": (
            "C\u2082\u00b7t^(-D\u2082)\u00b7cos(\u03c9_cal\u00b7t+\u03c6\u2082)",
            [("C\u2082", "_C2"), ("D\u2082", "_D2"),
             ("\u03c9_cal", "_W_cal"), ("\u03c6\u2082", "_PHI2")]),
    }

    def components(self, t):
        """Double-damped hybrid: both oscillators have independent damping."""
        t = np.asarray(t, float)
        t_safe = np.maximum(t, 0.1)
        return {
            "A (constant)":                        np.full_like(t_safe, self._A),
            "B\u00b7log\u2081\u2080(t)":            self._B * np.log10(t_safe),
            "damped log osc (\u03c9_log)":          self._C1 * t_safe ** (-self._D1) * np.cos(
                self._W_log * np.log(t_safe) + self._PHI1),
            "damped cal osc (\u03c9_cal)":          self._C2 * t_safe ** (-self._D2) * np.cos(
                self._W_cal * t_safe + self._PHI2),
        }


class Hyb2LModel(LPPLModel):
    """HybPPL + 2nd log-periodic oscillation.

    Fits: log10(price) = A + B*log10(t)
                       + C1*t^(-D1)*cos(W1*ln(t)+PHI1)
                       + C2*cos(Wc*t+PHI2)
                       + C3*t^(-D2)*cos(W2*ln(t)+PHI3)

    Adds a second damped log-periodic harmonic to the baseline HybPPL.
    13 parameters.
    """
    name = "HybPPL +2L"
    short_name = "hyb2l"
    legend_name = "Hyb2L"
    dash_style = "dashdot"
    quantized = True

    # Fitted parameters (will be overwritten by fit_hyb2l.py --update)
    _A    = -1.122443  
    _B    =                             5.028389  
    _C1   =                             0.771822  
    _W1   =                        7.511846  
    _PHI1 =                             1.270203  
    _D1   =                             0.784741  
    _C2   =                             0.249390  
    _Wc   =                             1.721001  
    _PHI2 = -1.768620  
    _C3   =                             0.420054  
    _W2   =                        15.989167  
    _PHI3 =                             1.895992  
    _D2   =                             1.045984  

    def _lppl_log10(self, t):
        t = np.asarray(t, float)
        t_safe = np.maximum(t, 0.1)
        osc1 = self._C1 * t_safe ** (-self._D1) * np.cos(self._W1 * np.log(t_safe) + self._PHI1)
        cal  = self._C2 * np.cos(self._Wc * t_safe + self._PHI2)
        osc2 = self._C3 * t_safe ** (-self._D2) * np.cos(self._W2 * np.log(t_safe) + self._PHI3)
        return self._A + self._B * np.log10(t_safe) + osc1 + cal + osc2

    component_names = [
        "A (constant)",
        "B\u00b7log\u2081\u2080(t)",
        "damped log osc 1 (\u03c9\u2081)",
        "undamped cal osc (\u03c9_cal)",
        "damped log osc 2 (\u03c9\u2082)",
    ]
    formula_log10_latex = (
        r"A + B \log_{10}(t)"
        r" + C_1 t^{-D_1} \cos(\omega_1 \ln t + \varphi_1)"
        r" + C_2 \cos(\omega_c t + \varphi_2)"
        r" + C_3 t^{-D_2} \cos(\omega_2 \ln t + \varphi_3)"
    )
    formula_product_latex = (
        r"10^A \cdot t^B"
        r" \cdot 10^{\,C_1 t^{-D_1} \cos(\omega_1 \ln t + \varphi_1)}"
        r" \cdot 10^{\,C_2 \cos(\omega_c t + \varphi_2)}"
        r" \cdot 10^{\,C_3 t^{-D_2} \cos(\omega_2 \ln t + \varphi_3)}"
    )
    component_details = {
        "A (constant)":           ("A", [("A", "_A")]),
        "B\u00b7log\u2081\u2080(t)": ("B\u00b7log\u2081\u2080(t)", [("B", "_B")]),
        "damped log osc 1 (\u03c9\u2081)": (
            "C\u2081\u00b7t^(-D\u2081)\u00b7cos(\u03c9\u2081\u00b7ln(t)+\u03c6\u2081)",
            [("C\u2081", "_C1"), ("D\u2081", "_D1"),
             ("\u03c9\u2081", "_W1"), ("\u03c6\u2081", "_PHI1")]),
        "undamped cal osc (\u03c9_cal)": (
            "C\u2082\u00b7cos(\u03c9_c\u00b7t+\u03c6\u2082)",
            [("C\u2082", "_C2"), ("\u03c9_c", "_Wc"), ("\u03c6\u2082", "_PHI2")]),
        "damped log osc 2 (\u03c9\u2082)": (
            "C\u2083\u00b7t^(-D\u2082)\u00b7cos(\u03c9\u2082\u00b7ln(t)+\u03c6\u2083)",
            [("C\u2083", "_C3"), ("D\u2082", "_D2"),
             ("\u03c9\u2082", "_W2"), ("\u03c6\u2083", "_PHI3")]),
    }

    def components(self, t):
        t = np.asarray(t, float)
        t_safe = np.maximum(t, 0.1)
        return {
            "A (constant)":                np.full_like(t_safe, self._A),
            "B\u00b7log\u2081\u2080(t)":    self._B * np.log10(t_safe),
            "damped log osc 1 (\u03c9\u2081)": self._C1 * t_safe ** (-self._D1) * np.cos(
                self._W1 * np.log(t_safe) + self._PHI1),
            "undamped cal osc (\u03c9_cal)": self._C2 * np.cos(
                self._Wc * t_safe + self._PHI2),
            "damped log osc 2 (\u03c9\u2082)": self._C3 * t_safe ** (-self._D2) * np.cos(
                self._W2 * np.log(t_safe) + self._PHI3),
        }


class Hyb2CModel(LPPLModel):
    """HybPPL + 2nd calendar-periodic oscillation.

    Fits: log10(price) = A + B*log10(t)
                       + C1*t^(-D)*cos(W1*ln(t)+PHI1)
                       + C2*cos(Wc1*t+PHI2)
                       + C3*cos(Wc2*t+PHI3)

    Adds a second undamped calendar-periodic term. The 2nd frequency
    (~1.88yr) is roughly half the halving cycle — may capture
    sub-halving market structure.
    12 parameters.
    """
    name = "HybPPL +2C"
    short_name = "hyb2c"
    legend_name = "Hyb2C"
    dash_style = "dashdot"
    quantized = True

    # Fitted parameters (will be overwritten by fit_hyb2c.py --update)
    _A    = -1.148713  
    _B    =                             5.059806  
    _C1   =                             0.769365  
    _W1   =                             7.417911  
    _PHI1 =                             1.589607  
    _D    =                             0.760610  
    _C2   =                             0.226195  
    _Wc1  =                             1.744830  
    _PHI2 = -2.065458  
    _C3   =                             0.104349  
    _Wc2  =                             3.304101  
    _PHI3 = -2.637023  

    def _lppl_log10(self, t):
        t = np.asarray(t, float)
        t_safe = np.maximum(t, 0.1)
        osc  = self._C1 * t_safe ** (-self._D) * np.cos(self._W1 * np.log(t_safe) + self._PHI1)
        cal1 = self._C2 * np.cos(self._Wc1 * t_safe + self._PHI2)
        cal2 = self._C3 * np.cos(self._Wc2 * t_safe + self._PHI3)
        return self._A + self._B * np.log10(t_safe) + osc + cal1 + cal2

    component_names = [
        "A (constant)",
        "B\u00b7log\u2081\u2080(t)",
        "damped log osc (\u03c9_log)",
        "undamped cal osc 1 (\u03c9_c\u2081)",
        "undamped cal osc 2 (\u03c9_c\u2082)",
    ]
    formula_log10_latex = (
        r"A + B \log_{10}(t)"
        r" + C_1 t^{-D} \cos(\omega_1 \ln t + \varphi_1)"
        r" + C_2 \cos(\omega_{c1} t + \varphi_2)"
        r" + C_3 \cos(\omega_{c2} t + \varphi_3)"
    )
    formula_product_latex = (
        r"10^A \cdot t^B"
        r" \cdot 10^{\,C_1 t^{-D} \cos(\omega_1 \ln t + \varphi_1)}"
        r" \cdot 10^{\,C_2 \cos(\omega_{c1} t + \varphi_2)}"
        r" \cdot 10^{\,C_3 \cos(\omega_{c2} t + \varphi_3)}"
    )
    component_details = {
        "A (constant)":           ("A", [("A", "_A")]),
        "B\u00b7log\u2081\u2080(t)": ("B\u00b7log\u2081\u2080(t)", [("B", "_B")]),
        "damped log osc (\u03c9_log)": (
            "C\u2081\u00b7t^(-D)\u00b7cos(\u03c9\u2081\u00b7ln(t)+\u03c6\u2081)",
            [("C\u2081", "_C1"), ("D", "_D"),
             ("\u03c9\u2081", "_W1"), ("\u03c6\u2081", "_PHI1")]),
        "undamped cal osc 1 (\u03c9_c\u2081)": (
            "C\u2082\u00b7cos(\u03c9_c\u2081\u00b7t+\u03c6\u2082)",
            [("C\u2082", "_C2"), ("\u03c9_c\u2081", "_Wc1"), ("\u03c6\u2082", "_PHI2")]),
        "undamped cal osc 2 (\u03c9_c\u2082)": (
            "C\u2083\u00b7cos(\u03c9_c\u2082\u00b7t+\u03c6\u2083)",
            [("C\u2083", "_C3"), ("\u03c9_c\u2082", "_Wc2"), ("\u03c6\u2083", "_PHI3")]),
    }

    def components(self, t):
        t = np.asarray(t, float)
        t_safe = np.maximum(t, 0.1)
        return {
            "A (constant)":                    np.full_like(t_safe, self._A),
            "B\u00b7log\u2081\u2080(t)":        self._B * np.log10(t_safe),
            "damped log osc (\u03c9_log)":      self._C1 * t_safe ** (-self._D) * np.cos(
                self._W1 * np.log(t_safe) + self._PHI1),
            "undamped cal osc 1 (\u03c9_c\u2081)": self._C2 * np.cos(
                self._Wc1 * t_safe + self._PHI2),
            "undamped cal osc 2 (\u03c9_c\u2082)": self._C3 * np.cos(
                self._Wc2 * t_safe + self._PHI3),
        }


class Hyb2BModel(LPPLModel):
    """HybPPL + 2nd log-periodic + 2nd calendar-periodic.

    Fits: log10(price) = A + B*log10(t)
                       + C1*t^(-D1)*cos(W1*ln(t)+PHI1)
                       + C2*cos(Wc1*t+PHI2)
                       + C3*t^(-D2)*cos(W2*ln(t)+PHI3)
                       + C4*cos(Wc2*t+PHI4)

    Full second-frequency model: both log-periodic and calendar-periodic
    get a second harmonic. 16 parameters — highest R² in the family.
    """
    name = "HybPPL +2B"
    short_name = "hyb2b"
    legend_name = "Hyb2B"
    dash_style = "dashdot"
    quantized = True

    # Fitted parameters (will be overwritten by fit_hyb2b.py --update)
    _A    = -1.127367  
    _B    =                             5.038356  
    _C1   =                             0.920931  
    _W1   =                            7.547611  
    _PHI1 =                             1.311097  
    _D1   =                             0.854906  
    _C2   =                             0.231308  
    _Wc1  =                             1.733183  
    _PHI2 = -1.894996  
    _C3   =                             0.465909  
    _W2   =                    16.299463  
    _PHI3 =                          1.858721  
    _D2   =                             1.285083  
    _C4   =                             0.099326  
    _Wc2  =                             3.384362  
    _PHI4 =              2.800572  

    def _lppl_log10(self, t):
        t = np.asarray(t, float)
        t_safe = np.maximum(t, 0.1)
        osc1 = self._C1 * t_safe ** (-self._D1) * np.cos(self._W1 * np.log(t_safe) + self._PHI1)
        cal1 = self._C2 * np.cos(self._Wc1 * t_safe + self._PHI2)
        osc2 = self._C3 * t_safe ** (-self._D2) * np.cos(self._W2 * np.log(t_safe) + self._PHI3)
        cal2 = self._C4 * np.cos(self._Wc2 * t_safe + self._PHI4)
        return self._A + self._B * np.log10(t_safe) + osc1 + cal1 + osc2 + cal2

    component_names = [
        "A (constant)",
        "B\u00b7log\u2081\u2080(t)",
        "damped log osc 1 (\u03c9_l\u2081)",
        "undamped cal osc 1 (\u03c9_c\u2081)",
        "damped log osc 2 (\u03c9_l\u2082)",
        "undamped cal osc 2 (\u03c9_c\u2082)",
    ]
    formula_log10_latex = (
        r"A + B \log_{10}(t)"
        r" + C_1 t^{-D_1} \cos(\omega_{l1} \ln t + \varphi_1)"
        r" + C_2 \cos(\omega_{c1} t + \varphi_2)"
        r" + C_3 t^{-D_2} \cos(\omega_{l2} \ln t + \varphi_3)"
        r" + C_4 \cos(\omega_{c2} t + \varphi_4)"
    )
    formula_product_latex = (
        r"10^A \cdot t^B"
        r" \cdot 10^{\,C_1 t^{-D_1} \cos(\omega_{l1} \ln t + \varphi_1)}"
        r" \cdot 10^{\,C_2 \cos(\omega_{c1} t + \varphi_2)}"
        r" \cdot 10^{\,C_3 t^{-D_2} \cos(\omega_{l2} \ln t + \varphi_3)}"
        r" \cdot 10^{\,C_4 \cos(\omega_{c2} t + \varphi_4)}"
    )
    component_details = {
        "A (constant)":           ("A", [("A", "_A")]),
        "B\u00b7log\u2081\u2080(t)": ("B\u00b7log\u2081\u2080(t)", [("B", "_B")]),
        "damped log osc 1 (\u03c9_l\u2081)": (
            "C\u2081\u00b7t^(-D\u2081)\u00b7cos(\u03c9_l\u2081\u00b7ln(t)+\u03c6\u2081)",
            [("C\u2081", "_C1"), ("D\u2081", "_D1"),
             ("\u03c9_l\u2081", "_W1"), ("\u03c6\u2081", "_PHI1")]),
        "undamped cal osc 1 (\u03c9_c\u2081)": (
            "C\u2082\u00b7cos(\u03c9_c\u2081\u00b7t+\u03c6\u2082)",
            [("C\u2082", "_C2"), ("\u03c9_c\u2081", "_Wc1"), ("\u03c6\u2082", "_PHI2")]),
        "damped log osc 2 (\u03c9_l\u2082)": (
            "C\u2083\u00b7t^(-D\u2082)\u00b7cos(\u03c9_l\u2082\u00b7ln(t)+\u03c6\u2083)",
            [("C\u2083", "_C3"), ("D\u2082", "_D2"),
             ("\u03c9_l\u2082", "_W2"), ("\u03c6\u2083", "_PHI3")]),
        "undamped cal osc 2 (\u03c9_c\u2082)": (
            "C\u2084\u00b7cos(\u03c9_c\u2082\u00b7t+\u03c6\u2084)",
            [("C\u2084", "_C4"), ("\u03c9_c\u2082", "_Wc2"), ("\u03c6\u2084", "_PHI4")]),
    }

    def components(self, t):
        t = np.asarray(t, float)
        t_safe = np.maximum(t, 0.1)
        return {
            "A (constant)":                        np.full_like(t_safe, self._A),
            "B\u00b7log\u2081\u2080(t)":            self._B * np.log10(t_safe),
            "damped log osc 1 (\u03c9_l\u2081)":   self._C1 * t_safe ** (-self._D1) * np.cos(
                self._W1 * np.log(t_safe) + self._PHI1),
            "undamped cal osc 1 (\u03c9_c\u2081)": self._C2 * np.cos(
                self._Wc1 * t_safe + self._PHI2),
            "damped log osc 2 (\u03c9_l\u2082)":   self._C3 * t_safe ** (-self._D2) * np.cos(
                self._W2 * np.log(t_safe) + self._PHI3),
            "undamped cal osc 2 (\u03c9_c\u2082)": self._C4 * np.cos(
                self._Wc2 * t_safe + self._PHI4),
        }


class Hyb4DModel(LPPLModel):
    """HybPPL 4D — all 4 oscillatory components damped.

    Fits: log10(price) = A + B*log10(t)
                       + C1*t^(-D1)*cos(W1*ln(t)+PHI1)
                       + C2*t^(-Dc1)*cos(Wc1*t+PHI2)
                       + C3*t^(-D2)*cos(W2*ln(t)+PHI3)
                       + C4*t^(-Dc2)*cos(Wc2*t+PHI4)

    All four oscillators carry damping exponents. 18 parameters.
    Compared to Hyb2B (16 params, R²=0.993), adding 2 extra D params
    yields WORSE fit (R²=0.992, BIC=-22624 vs -23203). The calendar
    terms resist damping — Dc2≈0.076 is near zero, meaning the 2nd
    calendar oscillator WANTS to be undamped.
    """
    name = "HybPPL 4D"
    short_name = "hyb4d"
    legend_name = "Hyb4D"
    dash_style = "dashdot"
    quantized = True

    # Fitted parameters (will be overwritten by fit_hyb4d.py --update)
    _A    = -1.083371  
    _B    =                             4.967083  
    _C1   =                             0.451511  
    _W1   =                            4.479893  
    _PHI1 =                             1.359313  
    _D1   =                             0.761569  
    _C2   =                             0.533966  
    _Wc1  =                             1.745428  
    _PHI2 =  -2.105232  
    _Dc1  =                             0.328548  
    _C3   =                             1.010192  
    _W2   =                       7.521997  
    _PHI3 =                          1.352551  
    _D2   =                             1.087688  
    _C4   =                             0.646083  
    _Wc2  =                       10.309991  
    _PHI4 =       -1.222082  
    _Dc2  =                             1.363717  

    def _lppl_log10(self, t):
        t = np.asarray(t, float)
        t_safe = np.maximum(t, 0.1)
        osc1 = self._C1 * t_safe ** (-self._D1) * np.cos(self._W1 * np.log(t_safe) + self._PHI1)
        cal1 = self._C2 * t_safe ** (-self._Dc1) * np.cos(self._Wc1 * t_safe + self._PHI2)
        osc2 = self._C3 * t_safe ** (-self._D2) * np.cos(self._W2 * np.log(t_safe) + self._PHI3)
        cal2 = self._C4 * t_safe ** (-self._Dc2) * np.cos(self._Wc2 * t_safe + self._PHI4)
        return self._A + self._B * np.log10(t_safe) + osc1 + cal1 + osc2 + cal2

    component_names = [
        "A (constant)",
        "B\u00b7log\u2081\u2080(t)",
        "damped log osc 1 (\u03c9_l\u2081)",
        "damped cal osc 1 (\u03c9_c\u2081)",
        "damped log osc 2 (\u03c9_l\u2082)",
        "damped cal osc 2 (\u03c9_c\u2082)",
    ]
    formula_log10_latex = (
        r"A + B \log_{10}(t)"
        r" + C_1 t^{-D_1} \cos(\omega_{l1} \ln t + \varphi_1)"
        r" + C_2 t^{-D_{c1}} \cos(\omega_{c1} t + \varphi_2)"
        r" + C_3 t^{-D_2} \cos(\omega_{l2} \ln t + \varphi_3)"
        r" + C_4 t^{-D_{c2}} \cos(\omega_{c2} t + \varphi_4)"
    )
    formula_product_latex = (
        r"10^A \cdot t^B"
        r" \cdot 10^{\,C_1 t^{-D_1} \cos(\omega_{l1} \ln t + \varphi_1)}"
        r" \cdot 10^{\,C_2 t^{-D_{c1}} \cos(\omega_{c1} t + \varphi_2)}"
        r" \cdot 10^{\,C_3 t^{-D_2} \cos(\omega_{l2} \ln t + \varphi_3)}"
        r" \cdot 10^{\,C_4 t^{-D_{c2}} \cos(\omega_{c2} t + \varphi_4)}"
    )
    component_details = {
        "A (constant)":           ("A", [("A", "_A")]),
        "B\u00b7log\u2081\u2080(t)": ("B\u00b7log\u2081\u2080(t)", [("B", "_B")]),
        "damped log osc 1 (\u03c9_l\u2081)": (
            "C\u2081\u00b7t^(-D\u2081)\u00b7cos(\u03c9_l\u2081\u00b7ln(t)+\u03c6\u2081)",
            [("C\u2081", "_C1"), ("D\u2081", "_D1"),
             ("\u03c9_l\u2081", "_W1"), ("\u03c6\u2081", "_PHI1")]),
        "damped cal osc 1 (\u03c9_c\u2081)": (
            "C\u2082\u00b7t^(-D_c\u2081)\u00b7cos(\u03c9_c\u2081\u00b7t+\u03c6\u2082)",
            [("C\u2082", "_C2"), ("D_c\u2081", "_Dc1"),
             ("\u03c9_c\u2081", "_Wc1"), ("\u03c6\u2082", "_PHI2")]),
        "damped log osc 2 (\u03c9_l\u2082)": (
            "C\u2083\u00b7t^(-D\u2082)\u00b7cos(\u03c9_l\u2082\u00b7ln(t)+\u03c6\u2083)",
            [("C\u2083", "_C3"), ("D\u2082", "_D2"),
             ("\u03c9_l\u2082", "_W2"), ("\u03c6\u2083", "_PHI3")]),
        "damped cal osc 2 (\u03c9_c\u2082)": (
            "C\u2084\u00b7t^(-D_c\u2082)\u00b7cos(\u03c9_c\u2082\u00b7t+\u03c6\u2084)",
            [("C\u2084", "_C4"), ("D_c\u2082", "_Dc2"),
             ("\u03c9_c\u2082", "_Wc2"), ("\u03c6\u2084", "_PHI4")]),
    }

    def components(self, t):
        t = np.asarray(t, float)
        t_safe = np.maximum(t, 0.1)
        return {
            "A (constant)":                        np.full_like(t_safe, self._A),
            "B\u00b7log\u2081\u2080(t)":            self._B * np.log10(t_safe),
            "damped log osc 1 (\u03c9_l\u2081)":   self._C1 * t_safe ** (-self._D1) * np.cos(
                self._W1 * np.log(t_safe) + self._PHI1),
            "damped cal osc 1 (\u03c9_c\u2081)":   self._C2 * t_safe ** (-self._Dc1) * np.cos(
                self._Wc1 * t_safe + self._PHI2),
            "damped log osc 2 (\u03c9_l\u2082)":   self._C3 * t_safe ** (-self._D2) * np.cos(
                self._W2 * np.log(t_safe) + self._PHI3),
            "damped cal osc 2 (\u03c9_c\u2082)":   self._C4 * t_safe ** (-self._Dc2) * np.cos(
                self._Wc2 * t_safe + self._PHI4),
        }


# ── EPPL config params (auto-generated) ──
_EPPL_CONFIG_PARAMS = {
    "ecfg_0_0": {"n_log": 0, "n_cal": 0, "log_damps": [], "cal_damps": [], "params": {"A": -1.151266, "B": 5.045307}, "r2": 0.963473, "sigma": 0.292899},
    "ecfg_0_1d": {"n_log": 0, "n_cal": 1, "log_damps": [], "cal_damps": ['d'], "params": {"A": -1.165702, "B": 5.060038, "C_cal": 0.365178, "W_cal": 1.746705, "PHI_cal": -2.102961, "w_cal": 0.052360}, "r2": 0.981449, "sigma": 0.208736},
    "ecfg_0_1u": {"n_log": 0, "n_cal": 1, "log_damps": [], "cal_damps": ['u'], "params": {"A": -1.212697, "B": 5.110538, "C_cal": 0.276084, "W_cal": 1.766147, "PHI_cal": -2.285706}, "r2": 0.979819, "sigma": 0.217715},
    "ecfg_0_2dd": {"n_log": 0, "n_cal": 2, "log_damps": [], "cal_damps": ['d', 'd'], "params": {"A": -1.075871, "B": 4.967702, "C_cal1": 0.384601, "W_cal1": 1.720510, "PHI_cal1": -1.854173, "w_cal1": 0.054486, "C_cal2": 0.606838, "W_cal2": 4.221963, "PHI_cal2": -2.147123, "w_cal2": 0.329148}, "r2": 0.986605, "sigma": 0.177371},
    "ecfg_0_2du": {"n_log": 0, "n_cal": 2, "log_damps": [], "cal_damps": ['d', 'u'], "params": {"A": -1.102044, "B": 4.993802, "C_cal1": 0.681541, "W_cal1": 4.111506, "PHI_cal1": -1.989120, "w_cal1": 0.338403, "C_cal2": 0.299630, "W_cal2": 1.729510, "PHI_cal2": -1.898949}, "r2": 0.985819, "sigma": 0.182502},
    "ecfg_0_2uu": {"n_log": 0, "n_cal": 2, "log_damps": [], "cal_damps": ['u', 'u'], "params": {"A": -1.191400, "B": 5.088347, "C_cal1": 0.279430, "W_cal1": 1.763129, "PHI_cal1": -2.224057, "C_cal2": 0.127285, "W_cal2": 3.107834, "PHI_cal2": -0.670672}, "r2": 0.983251, "sigma": 0.198341},
    "ecfg_1d_0": {"n_log": 1, "n_cal": 0, "log_damps": ['d'], "cal_damps": [], "params": {"A": -1.116268, "B": 5.020582, "C_log": 0.534458, "W_log": 7.703257, "PHI_log": 1.200048, "w_log": 0.098318}, "r2": 0.983275, "sigma": 0.198194},
    "ecfg_1d_1d": {"n_log": 1, "n_cal": 1, "log_damps": ['d'], "cal_damps": ['d'], "params": {"A": -1.149520, "B": 5.058353, "C_log": 0.473499, "W_log": 7.759025, "PHI_log": 1.317795, "w_log": 0.105992, "C_cal": 0.221701, "W_cal": 1.841840, "PHI_cal": 2.992332, "w_cal": 0.031637}, "r2": 0.989991, "sigma": 0.153323},
    "ecfg_1d_1u": {"n_log": 1, "n_cal": 1, "log_damps": ['d'], "cal_damps": ['u'], "params": {"A": -1.158554, "B": 5.048250, "C_log": 0.659861, "W_log": 6.423363, "PHI_log": 1.800146, "w_log": 0.326408, "C_cal": 0.300126, "W_cal": 1.722904, "PHI_cal": -1.815668}, "r2": 0.985516, "sigma": 0.184440},
    "ecfg_1d_2dd": {"n_log": 1, "n_cal": 2, "log_damps": ['d'], "cal_damps": ['d', 'd'], "params": {"A": -1.145143, "B": 5.054010, "C_log": 0.485187, "W_log": 7.799450, "PHI_log": 1.261222, "w_log": 0.106239, "C_cal1": 0.221165, "W_cal1": 1.845180, "PHI_cal1": 2.943720, "w_cal1": 0.031383, "C_cal2": 0.236481, "W_cal2": 10.296194, "PHI_cal2": -1.210526, "w_cal2": 0.177048}, "r2": 0.991999, "sigma": 0.137082},
    "ecfg_1d_2du": {"n_log": 1, "n_cal": 2, "log_damps": ['d'], "cal_damps": ['d', 'u'], "params": {"A": -1.155137, "B": 5.068999, "C_log": 0.553972, "W_log": 7.760804, "PHI_log": 1.461539, "w_log": 0.111944, "C_cal1": 0.250861, "W_cal1": 1.874969, "PHI_cal1": 2.599576, "w_cal1": 0.043836, "C_cal2": 0.116181, "W_cal2": 3.340216, "PHI_cal2": -3.091762}, "r2": 0.992296, "sigma": 0.134514},
    "ecfg_1d_2uu": {"n_log": 1, "n_cal": 2, "log_damps": ['d'], "cal_damps": ['u', 'u'], "params": {"A": -1.180604, "B": 5.095353, "C_log": 0.541874, "W_log": 7.721297, "PHI_log": 1.487071, "w_log": 0.106655, "C_cal1": 0.200973, "W_cal1": 1.879977, "PHI_cal1": 2.539937, "C_cal2": 0.112040, "W_cal2": 3.342643, "PHI_cal2": -3.111217}, "r2": 0.992154, "sigma": 0.135752},
    "ecfg_1u_0": {"n_log": 1, "n_cal": 0, "log_damps": ['u'], "cal_damps": [], "params": {"A": -1.208695, "B": 5.142448, "C_log": 0.229647, "W_log": 7.461864, "PHI_log": 1.512380}, "r2": 0.974795, "sigma": 0.243308},
    "ecfg_1u_1d": {"n_log": 1, "n_cal": 1, "log_damps": ['u'], "cal_damps": ['d'], "params": {"A": -1.194186, "B": 5.112332, "C_log": 0.174712, "W_log": 7.322020, "PHI_log": 1.641408, "C_cal": 0.296022, "W_cal": 1.739259, "PHI_cal": -2.022442, "w_cal": 0.044610}, "r2": 0.987416, "sigma": 0.171915},
    "ecfg_1u_1u": {"n_log": 1, "n_cal": 1, "log_damps": ['u'], "cal_damps": ['u'], "params": {"A": -1.249924, "B": 5.178732, "C_log": 0.182666, "W_log": 7.468430, "PHI_log": 1.521962, "C_cal": 0.240251, "W_cal": 1.762710, "PHI_cal": -2.280680}, "r2": 0.986674, "sigma": 0.176914},
    "ecfg_1u_2dd": {"n_log": 1, "n_cal": 2, "log_damps": ['u'], "cal_damps": ['d', 'd'], "params": {"A": -1.091268, "B": 4.980447, "C_log": 0.142288, "W_log": 6.477240, "PHI_log": -3.051461, "C_cal1": 0.657768, "W_cal1": 4.522944, "PHI_cal1": -2.904695, "w_cal1": 0.369257, "C_cal2": 0.338404, "W_cal2": 1.734613, "PHI_cal2": -2.005360, "w_cal2": 0.050640}, "r2": 0.989877, "sigma": 0.154190},
    "ecfg_1u_2du": {"n_log": 1, "n_cal": 2, "log_damps": ['u'], "cal_damps": ['d', 'u'], "params": {"A": -1.174182, "B": 5.088360, "C_log": 0.160271, "W_log": 7.184105, "PHI_log": 1.924735, "C_cal1": 0.305905, "W_cal1": 1.742232, "PHI_cal1": -2.046712, "w_cal1": 0.047178, "C_cal2": 0.105911, "W_cal2": 3.149668, "PHI_cal2": -1.037382}, "r2": 0.989698, "sigma": 0.155553},
    "ecfg_1u_2uu": {"n_log": 1, "n_cal": 2, "log_damps": ['u'], "cal_damps": ['u', 'u'], "params": {"A": -1.225812, "B": 5.150213, "C_log": 0.169671, "W_log": 7.342145, "PHI_log": 1.768895, "C_cal1": 0.107206, "W_cal1": 3.136142, "PHI_cal1": -1.011726, "C_cal2": 0.245774, "W_cal2": 1.759871, "PHI_cal2": -2.233875}, "r2": 0.989017, "sigma": 0.160612},
    "ecfg_2dd_0": {"n_log": 2, "n_cal": 0, "log_damps": ['d', 'd'], "cal_damps": [], "params": {"A": -1.098294, "B": 4.986456, "C_log1": 0.516240, "W_log1": 7.701133, "PHI_log1": 1.206983, "w_log1": 0.093726, "C_log2": 0.187359, "W_log2": 21.031039, "PHI_log2": -1.358596, "w_log2": 0.026954}, "r2": 0.988459, "sigma": 0.164637},
    "ecfg_2dd_1d": {"n_log": 2, "n_cal": 1, "log_damps": ['d', 'd'], "cal_damps": ['d'], "params": {"A": -1.136795, "B": 5.045659, "C_log1": 0.485676, "W_log1": 7.820189, "PHI_log1": 1.228629, "w_log1": 0.106116, "C_log2": 0.267504, "W_log2": 16.641486, "PHI_log2": 1.557823, "w_log2": 0.250514, "C_cal": 0.219762, "W_cal": 1.840442, "PHI_cal": 2.999858, "w_cal": 0.030307}, "r2": 0.991557, "sigma": 0.140815},
    "ecfg_2dd_1u": {"n_log": 2, "n_cal": 1, "log_damps": ['d', 'd'], "cal_damps": ['u'], "params": {"A": -1.173964, "B": 5.082359, "C_log1": 0.484407, "W_log1": 7.866751, "PHI_log1": 1.222107, "w_log1": 0.105643, "C_log2": 0.263073, "W_log2": 16.657208, "PHI_log2": 1.541361, "w_log2": 0.251376, "C_cal": 0.196148, "W_cal": 1.852316, "PHI_cal": 2.853705}, "r2": 0.991231, "sigma": 0.143511},
    "ecfg_2dd_2dd": {"n_log": 2, "n_cal": 2, "log_damps": ['d', 'd'], "cal_damps": ['d', 'd'], "params": {"A": -1.120760, "B": 5.013611, "C_log1": 0.183307, "W_log1": 15.188552, "PHI_log1": 2.827864, "w_log1": 0.065551, "C_log2": 0.614838, "W_log2": 6.591462, "PHI_log2": 1.621032, "w_log2": 0.296897, "C_cal1": 0.470199, "W_cal1": 1.712753, "PHI_cal1": -1.762880, "w_cal1": 0.054554, "C_cal2": 0.200744, "W_cal2": 10.348355, "PHI_cal2": -1.384265, "w_cal2": 0.163335}, "r2": 0.990982, "sigma": 0.145538},
    "ecfg_2dd_2du": {"n_log": 2, "n_cal": 2, "log_damps": ['d', 'd'], "cal_damps": ['d', 'u'], "params": {"A": -1.145157, "B": 5.059132, "C_log1": 0.568498, "W_log1": 7.842001, "PHI_log1": 1.342119, "w_log1": 0.112074, "C_log2": 0.257709, "W_log2": 16.792996, "PHI_log2": 1.491315, "w_log2": 0.251204, "C_cal1": 0.248279, "W_cal1": 1.875250, "PHI_cal1": 2.583603, "w_cal1": 0.043292, "C_cal2": 0.113586, "W_cal2": 3.351850, "PHI_cal2": 3.054359}, "r2": 0.993730, "sigma": 0.121356},
    "ecfg_2dd_2uu": {"n_log": 2, "n_cal": 2, "log_damps": ['d', 'd'], "cal_damps": ['u', 'u'], "params": {"A": -1.145085, "B": 5.027990, "C_log1": 0.569611, "W_log1": 6.382713, "PHI_log1": 1.668908, "w_log1": 0.329824, "C_log2": 0.263088, "W_log2": 6.932122, "PHI_log2": 2.572149, "w_log2": 0.073758, "C_cal1": 0.238505, "W_cal1": 1.744952, "PHI_cal1": -2.062163, "C_cal2": 0.105770, "W_cal2": 3.321453, "PHI_cal2": -2.790874}, "r2": 0.992302, "sigma": 0.134458},
    "ecfg_2du_0": {"n_log": 2, "n_cal": 0, "log_damps": ['d', 'u'], "cal_damps": [], "params": {"A": -1.103801, "B": 4.994305, "C_log1": 0.517146, "W_log1": 7.692440, "PHI_log1": 1.221315, "w_log1": 0.094190, "C_log2": 0.154780, "W_log2": 20.983030, "PHI_log2": -1.239833}, "r2": 0.988090, "sigma": 0.167254},
    "ecfg_2du_1d": {"n_log": 2, "n_cal": 1, "log_damps": ['d', 'u'], "cal_damps": ['d'], "params": {"A": -1.110042, "B": 5.003659, "C_log1": 0.525361, "W_log1": 7.666056, "PHI_log1": 1.265369, "w_log1": 0.095200, "C_log2": 0.152188, "W_log2": 21.437884, "PHI_log2": -2.350409, "C_cal": 0.225039, "W_cal": 10.000000, "PHI_cal": -0.158333, "w_cal": 0.166283}, "r2": 0.989651, "sigma": 0.155906},
    "ecfg_2du_1u": {"n_log": 2, "n_cal": 1, "log_damps": ['d', 'u'], "cal_damps": ['u'], "params": {"A": -1.172924, "B": 5.066863, "C_log1": 0.615973, "W_log1": 6.268147, "PHI_log1": 1.587073, "w_log1": 0.329351, "C_log2": 0.149748, "W_log2": 6.644177, "PHI_log2": 2.990938, "C_cal": 0.274612, "W_cal": 1.720651, "PHI_cal": -1.863036}, "r2": 0.989523, "sigma": 0.156867},
    "ecfg_2du_2dd": {"n_log": 2, "n_cal": 2, "log_damps": ['d', 'u'], "cal_damps": ['d', 'd'], "params": {"A": -1.135129, "B": 5.041726, "C_log1": 0.486916, "W_log1": 7.768549, "PHI_log1": 1.262274, "w_log1": 0.105259, "C_log2": 0.084007, "W_log2": 36.995760, "PHI_log2": 2.484099, "C_cal1": 0.280495, "W_cal1": 1.838742, "PHI_cal1": 3.002790, "w_cal1": 0.015140, "C_cal2": 0.212663, "W_cal2": 10.196372, "PHI_cal2": -1.076265, "w_cal2": 0.178519}, "r2": 0.993261, "sigma": 0.125807},
    "ecfg_2du_2du": {"n_log": 2, "n_cal": 2, "log_damps": ['d', 'u'], "cal_damps": ['d', 'u'], "params": {"A": -1.075887, "B": 4.951547, "C_log1": 0.239522, "W_log1": 6.851421, "PHI_log1": 2.706161, "w_log1": 0.069137, "C_log2": 0.095089, "W_log2": 37.120799, "PHI_log2": 2.013799, "C_cal1": 0.714779, "W_cal1": 4.245647, "PHI_cal1": -2.546733, "w_cal1": 0.391479, "C_cal2": 0.265285, "W_cal2": 1.756029, "PHI_cal2": -2.206003}, "r2": 0.992379, "sigma": 0.133787},
    "ecfg_2du_2uu": {"n_log": 2, "n_cal": 2, "log_damps": ['d', 'u'], "cal_damps": ['u', 'u'], "params": {"A": -1.180398, "B": 5.091166, "C_log1": 0.532988, "W_log1": 7.765949, "PHI_log1": 1.430738, "w_log1": 0.106494, "C_log2": 0.061531, "W_log2": 37.188267, "PHI_log2": 1.933477, "C_cal1": 0.211318, "W_cal1": 1.872838, "PHI_cal1": 2.586059, "C_cal2": 0.093962, "W_cal2": 3.358052, "PHI_cal2": 3.056183}, "r2": 0.992867, "sigma": 0.129437},
    "ecfg_2uu_0": {"n_log": 2, "n_cal": 0, "log_damps": ['u', 'u'], "cal_damps": [], "params": {"A": -1.177812, "B": 5.087336, "C_log1": 0.240887, "W_log1": 7.186505, "PHI_log1": 1.862106, "C_log2": 0.179992, "W_log2": 20.890770, "PHI_log2": -1.108417}, "r2": 0.981277, "sigma": 0.209702},
    "ecfg_2uu_1d": {"n_log": 2, "n_cal": 1, "log_damps": ['u', 'u'], "cal_damps": ['d'], "params": {"A": -1.176547, "B": 5.084629, "C_log1": 0.183643, "W_log1": 7.218837, "PHI_log1": 1.745014, "C_log2": 0.089793, "W_log2": 21.010897, "PHI_log2": -1.335474, "C_cal": 0.265408, "W_cal": 1.724379, "PHI_cal": -1.892800, "w_cal": 0.052519}, "r2": 0.988443, "sigma": 0.164756},
    "ecfg_2uu_1u": {"n_log": 2, "n_cal": 1, "log_damps": ['u', 'u'], "cal_damps": ['u'], "params": {"A": -1.238939, "B": 5.160762, "C_log1": 0.181242, "W_log1": 7.390880, "PHI_log1": 1.599579, "C_log2": 0.096175, "W_log2": 37.178364, "PHI_log2": 1.917402, "C_cal": 0.253074, "W_cal": 1.759895, "PHI_cal": -2.251590}, "r2": 0.988597, "sigma": 0.163653},
    "ecfg_2uu_2dd": {"n_log": 2, "n_cal": 2, "log_damps": ['u', 'u'], "cal_damps": ['d', 'd'], "params": {"A": -1.114352, "B": 5.003745, "C_log1": 0.437968, "W_log1": 7.504648, "PHI_log1": 0.601108, "C_log2": 0.350714, "W_log2": 8.167941, "PHI_log2": 1.991249, "C_cal1": 0.369364, "W_cal1": 9.944103, "PHI_cal1": -0.663284, "w_cal1": 0.338171, "C_cal2": 0.250401, "W_cal2": 1.743487, "PHI_cal2": -2.095725, "w_cal2": 0.038398}, "r2": 0.991979, "sigma": 0.137257},
    "ecfg_2uu_2du": {"n_log": 2, "n_cal": 2, "log_damps": ['u', 'u'], "cal_damps": ['d', 'u'], "params": {"A": -1.100692, "B": 4.986303, "C_log1": 0.151518, "W_log1": 6.423261, "PHI_log1": -2.870923, "C_log2": 0.104270, "W_log2": 37.064445, "PHI_log2": 2.114849, "C_cal1": 0.775299, "W_cal1": 4.231143, "PHI_cal1": -2.476415, "w_cal1": 0.370175, "C_cal2": 0.290987, "W_cal2": 1.735518, "PHI_cal2": -2.034412}, "r2": 0.991901, "sigma": 0.137920},
    "ecfg_2uu_2uu": {"n_log": 2, "n_cal": 2, "log_damps": ['u', 'u'], "cal_damps": ['u', 'u'], "params": {"A": -1.167500, "B": 5.060876, "C_log1": 0.282164, "W_log1": 7.094909, "PHI_log1": 1.651485, "C_log2": 0.211309, "W_log2": 8.397933, "PHI_log2": 1.328479, "C_cal1": 0.202843, "W_cal1": 1.794284, "PHI_cal1": -2.677063, "C_cal2": 0.108634, "W_cal2": 3.304554, "PHI_cal2": -2.674513}, "r2": 0.991885, "sigma": 0.138058},
}

class EntropyPPLModel(_ShrinkingBandsMixin):
    """Entropy PPL — HybPPL variant with Shannon entropy envelope damping.

    Replaces the t^(-D) power-law damping of HybPPL with a normalized
    Shannon entropy envelope E(w*t) = max(-w*t*ln(w*t), 0) / (1/e).

    The entropy envelope peaks when adoption uncertainty is maximal
    (w*t = 1/e) and decays to zero when adoption is "resolved" (w*t = 1).

    Formula (2+2 version, 16 params):
        log10(price) = A + B*log10(t)
            + C1*E(w1*t)*cos(W1*ln(t)+P1)     # entropy-damped log-periodic 1
            + C3*E(w2*t)*cos(W2*ln(t)+P3)     # entropy-damped log-periodic 2
            + C2*cos(Wc1*t+P2)                 # undamped halving cycle
            + C4*cos(Wc2*t+P4)                 # undamped sub-halving

    R²=0.993320, σ=0.125028
    """
    name = "Entropy PPL"
    short_name = "eppl"
    legend_name = "EPPL"
    dash_style = "dot"
    quantized = True

    # ── Fitted parameters (EPPL 2+2) ────────────────────────────────────
    _A    = -1.167364
    _B    =  5.079560
    _C1   =  0.250431    # log osc 1 amplitude
    _W1   = 16.823756    # log osc 1 frequency
    _P1   =  1.460422    # log osc 1 phase
    _w1   =  0.251550    # log osc 1 entropy rate
    _C3   =  0.556269    # log osc 2 amplitude
    _W2   =  7.803554    # log osc 2 frequency
    _P3   =  1.373041    # log osc 2 phase
    _w2   =  0.107049    # log osc 2 entropy rate
    _C2   =  0.202747    # cal osc 1 amplitude
    _Wc1  =  1.881312    # cal osc 1 frequency (T=3.34yr)
    _P2   =  2.520900    # cal osc 1 phase
    _C4   =  0.113542    # cal osc 2 amplitude
    _Wc2  =  3.355482    # cal osc 2 frequency (T=1.87yr)
    _P4   =  3.033230    # cal osc 2 phase
    _sigma0_up   = 0.094900
    _alpha_up    = 0.346400
    _sigma0_down = 0.094900
    _alpha_down  = 0.434700
    _sigma       = 0.125028  # backward compat

    def __init__(self, price_years, price_prices, quantiles):
        self.fits = {}
        for q in quantiles:
            self.fits[q] = {"z": float(_lazy_norm().ppf(q))}
        self.quantiles = sorted(self.fits.keys())
        self._build_colors()

    @staticmethod
    def entropy_env(t, w):
        """Normalized Shannon entropy envelope: E(x) = max(-x*ln(x), 0) / (1/e)."""
        x = w * t
        raw = -x * np.log(np.maximum(x, 1e-30))
        return np.maximum(raw, 0.0) / (1.0 / np.e)

    def _model_log10(self, t):
        """Evaluate the 2+2 entropy PPL formula."""
        t_arr = np.asarray(t, float)
        scalar = t_arr.ndim == 0
        if scalar:
            t_arr = t_arr.reshape(1)
        t_safe = np.maximum(t_arr, 0.1)

        result = self._A + self._B * np.log10(t_safe)
        # Entropy-damped log-periodic term 1
        result += self._C1 * self.entropy_env(t_safe, self._w1) * np.cos(
            self._W1 * np.log(t_safe) + self._P1)
        # Entropy-damped log-periodic term 2
        result += self._C3 * self.entropy_env(t_safe, self._w2) * np.cos(
            self._W2 * np.log(t_safe) + self._P3)
        # Undamped halving cycle
        result += self._C2 * np.cos(self._Wc1 * t_safe + self._P2)
        # Undamped sub-halving
        result += self._C4 * np.cos(self._Wc2 * t_safe + self._P4)

        return float(result[0]) if scalar else result

    # price_at, interp_price, find_percentile inherited from _ShrinkingBandsMixin

    # ── Decomposition ────────────────────────────────────────────────────

    component_names = [
        "A (constant)",
        "B\u00b7log\u2081\u2080(t)",
        "entropy log osc 1 (\u03c9\u2081)",
        "entropy log osc 2 (\u03c9\u2082)",
        "undamped cal osc 1 (\u03c9_c\u2081)",
        "undamped cal osc 2 (\u03c9_c\u2082)",
    ]

    formula_log10_latex = (
        r"A + B \log_{10}(t)"
        r" + C_1 \cdot E(w_1 t) \cos(\omega_1 \ln t + \varphi_1)"
        r" + C_3 \cdot E(w_2 t) \cos(\omega_2 \ln t + \varphi_3)"
        r" + C_2 \cos(\omega_{c1} t + \varphi_2)"
        r" + C_4 \cos(\omega_{c2} t + \varphi_4)"
    )
    formula_product_latex = None  # too complex for product form

    @property
    def component_details(self):
        return {
            "A (constant)": (
                "A",
                [("A", "_A")],
            ),
            "B\u00b7log\u2081\u2080(t)": (
                "B\u00b7log\u2081\u2080(t)",
                [("B", "_B")],
            ),
            "entropy log osc 1 (\u03c9\u2081)": (
                "C\u2081\u00b7E(w\u2081\u00b7t)\u00b7cos(\u03c9\u2081\u00b7ln(t)+\u03c6\u2081)",
                [("C\u2081", "_C1"), ("\u03c9\u2081", "_W1"),
                 ("\u03c6\u2081", "_P1"), ("w\u2081", "_w1")],
            ),
            "entropy log osc 2 (\u03c9\u2082)": (
                "C\u2083\u00b7E(w\u2082\u00b7t)\u00b7cos(\u03c9\u2082\u00b7ln(t)+\u03c6\u2083)",
                [("C\u2083", "_C3"), ("\u03c9\u2082", "_W2"),
                 ("\u03c6\u2083", "_P3"), ("w\u2082", "_w2")],
            ),
            "undamped cal osc 1 (\u03c9_c\u2081)": (
                "C\u2082\u00b7cos(\u03c9_c\u2081\u00b7t+\u03c6\u2082)",
                [("C\u2082", "_C2"), ("\u03c9_c\u2081", "_Wc1"),
                 ("\u03c6\u2082", "_P2")],
            ),
            "undamped cal osc 2 (\u03c9_c\u2082)": (
                "C\u2084\u00b7cos(\u03c9_c\u2082\u00b7t+\u03c6\u2084)",
                [("C\u2084", "_C4"), ("\u03c9_c\u2082", "_Wc2"),
                 ("\u03c6\u2084", "_P4")],
            ),
        }

    def components(self, t):
        """Decompose into constant + trend + 4 oscillatory terms."""
        t_arr = np.asarray(t, float)
        scalar = t_arr.ndim == 0
        if scalar:
            t_arr = t_arr.reshape(1)
        t_safe = np.maximum(t_arr, 0.1)

        result = {
            "A (constant)":                    np.full_like(t_safe, self._A),
            "B\u00b7log\u2081\u2080(t)":        self._B * np.log10(t_safe),
            "entropy log osc 1 (\u03c9\u2081)": self._C1 * self.entropy_env(t_safe, self._w1) * np.cos(
                self._W1 * np.log(t_safe) + self._P1),
            "entropy log osc 2 (\u03c9\u2082)": self._C3 * self.entropy_env(t_safe, self._w2) * np.cos(
                self._W2 * np.log(t_safe) + self._P3),
            "undamped cal osc 1 (\u03c9_c\u2081)": self._C2 * np.cos(
                self._Wc1 * t_safe + self._P2),
            "undamped cal osc 2 (\u03c9_c\u2082)": self._C4 * np.cos(
                self._Wc2 * t_safe + self._P4),
        }
        if scalar:
            result = {k: float(v[0]) for k, v in result.items()}
        return result

    def _build_colors(self):
        """Warm amber/orange palette — entropy PPL model."""
        self.colors = {}
        n = len(self.quantiles)
        for i, q in enumerate(self.quantiles):
            frac = i / max(n - 1, 1)
            r = int(180 + 40 * frac)     # 180 → 220
            g = int(120 + 50 * frac)     # 120 → 170
            b = int(30 + 40 * frac)      # 30 → 70
            self.colors[q] = f"#{r:02x}{g:02x}{b:02x}"


class EPPLConfigModel(_ShrinkingBandsMixin):
    """Generic EPPL config model -- loads pre-fitted params for any config.

    Config key format: ecfg_{log_spec}_{cal_spec}
    where spec = "0" or "{count}{damps}" e.g. "2du" = 2 freqs, first damped,
    second undamped.

    Model: log10(price) = A + B*log10(t) + sum(log_osc_i) + sum(cal_osc_i)
    where:
      entropy-damped log: C * E(w*t) * cos(W * ln(t) + PHI)
      undamped log:       C * cos(W * ln(t) + PHI)
      entropy-damped cal: C * E(w*t) * cos(W * t + PHI)
      undamped cal:       C * cos(W * t + PHI)
    with E(x) = max(-x*ln(x), 0) / (1/e)   (normalized Shannon entropy envelope)
    """
    quantized = True

    @staticmethod
    def entropy_env(t, w):
        """Normalized Shannon entropy envelope: E(x) = max(-x*ln(x), 0) / (1/e)."""
        x = w * t
        raw = -x * np.log(np.maximum(x, 1e-30))
        return np.maximum(raw, 0.0) / (1.0 / np.e)

    def __init__(self, config_key, price_years, price_prices, quantiles,
                 *, cfg_override=None, sigma_override=None):
        if cfg_override is not None:
            cfg = copy.deepcopy(cfg_override)
        else:
            cfg = _EPPL_CONFIG_PARAMS.get(config_key)
            if cfg is None:
                raise ValueError(f"Unknown EPPL config: {config_key}")
            cfg = copy.deepcopy(cfg)
        self._config_key = config_key
        self._cfg = cfg
        self._params = cfg["params"]
        self._sigma = cfg.get("sigma")
        self._n_log = cfg["n_log"]
        self._n_cal = cfg["n_cal"]
        self._log_damps = cfg["log_damps"]
        self._cal_damps = cfg["cal_damps"]
        self.r2 = cfg["r2"]

        # Readable names
        self.name = config_key
        self.short_name = config_key
        spec = config_key.replace("ecfg_", "")
        self.legend_name = spec.upper()
        self.dash_style = "dot"

        if sigma_override is not None:
            # Per-request override: constant sigma, skip residual-based band fit.
            self._sigma = sigma_override
            self.fits = {q: {"z": float(_lazy_norm().ppf(q))} for q in quantiles}
            self.quantiles = sorted(self.fits.keys())
        else:
            # Build shrinking quantile bands from residuals
            mask = price_years >= T_MIN
            t_fit = price_years[mask]
            lp_fit = np.log10(price_prices[mask])
            residuals = lp_fit - self._model_log10(t_fit)
            self._init_shrinking_bands(t_fit, residuals, quantiles)
        self._build_colors()

    def _model_log10(self, t):
        """Evaluate the model at time t using stored params."""
        t = np.asarray(t, float)
        ts = np.maximum(t, 0.1)
        p = self._params
        result = p["A"] + p["B"] * np.log10(ts)

        # Log-periodic terms
        for i in range(self._n_log):
            suffix = str(i + 1) if self._n_log > 1 else ""
            C = p[f"C_log{suffix}"]
            W = p[f"W_log{suffix}"]
            PHI = p[f"PHI_log{suffix}"]
            if self._log_damps[i] == "d":
                w = p[f"w_log{suffix}"]
                result = result + C * self.entropy_env(ts, w) * np.cos(W * np.log(ts) + PHI)
            else:
                result = result + C * np.cos(W * np.log(ts) + PHI)

        # Calendar terms
        for i in range(self._n_cal):
            suffix = str(i + 1) if self._n_cal > 1 else ""
            C = p[f"C_cal{suffix}"]
            W = p[f"W_cal{suffix}"]
            PHI = p[f"PHI_cal{suffix}"]
            if self._cal_damps[i] == "d":
                w = p[f"w_cal{suffix}"]
                result = result + C * self.entropy_env(ts, w) * np.cos(W * ts + PHI)
            else:
                result = result + C * np.cos(W * ts + PHI)

        return result

    # price_at, interp_price, find_percentile inherited from _ShrinkingBandsMixin

    @property
    def component_names(self):
        names = ["A (constant)", "B\u00b7log\u2081\u2080(t)"]
        for i in range(self._n_log):
            d = self._log_damps[i]
            names.append(f"log osc {i+1} ({'entropy damped' if d == 'd' else 'undamped'})")
        for i in range(self._n_cal):
            d = self._cal_damps[i]
            names.append(f"cal osc {i+1} ({'entropy damped' if d == 'd' else 'undamped'})")
        return names

    @property
    def formula_log10_latex(self):
        parts = [r"A + B \log_{10}(t)"]
        for i in range(self._n_log):
            d = self._log_damps[i]
            idx = i + 1
            if d == "d":
                parts.append(rf"C_{{l{idx}}} E(w_{{l{idx}}} t) \cos(\omega_{{l{idx}}} \ln t + \varphi_{{l{idx}}})")
            else:
                parts.append(rf"C_{{l{idx}}} \cos(\omega_{{l{idx}}} \ln t + \varphi_{{l{idx}}})")
        for i in range(self._n_cal):
            d = self._cal_damps[i]
            idx = i + 1
            if d == "d":
                parts.append(rf"C_{{c{idx}}} E(w_{{c{idx}}} t) \cos(\omega_{{c{idx}}} t + \varphi_{{c{idx}}})")
            else:
                parts.append(rf"C_{{c{idx}}} \cos(\omega_{{c{idx}}} t + \varphi_{{c{idx}}})")
        return " + ".join(parts)

    @property
    def formula_product_latex(self):
        return None  # too complex for product form

    @property
    def component_details(self):
        det = {
            "A (constant)": ("A", [("A", "A")]),
            "B\u00b7log\u2081\u2080(t)": ("B\u00b7log\u2081\u2080(t)", [("B", "B")]),
        }
        for i in range(self._n_log):
            d = self._log_damps[i]
            name = f"log osc {i+1} ({'entropy damped' if d == 'd' else 'undamped'})"
            if d == "d":
                det[name] = (
                    f"C\u00b7E(w\u00b7t)\u00b7cos(\u03c9\u00b7ln(t)+\u03c6)",
                    [],
                )
            else:
                det[name] = ("C\u00b7cos(\u03c9\u00b7ln(t)+\u03c6)", [])
        for i in range(self._n_cal):
            d = self._cal_damps[i]
            name = f"cal osc {i+1} ({'entropy damped' if d == 'd' else 'undamped'})"
            if d == "d":
                det[name] = (
                    f"C\u00b7E(w\u00b7t)\u00b7cos(\u03c9\u00b7t+\u03c6)",
                    [],
                )
            else:
                det[name] = ("C\u00b7cos(\u03c9\u00b7t+\u03c6)", [])
        return det

    def components(self, t):
        """Decompose into individual additive terms."""
        t = np.asarray(t, float)
        ts = np.maximum(t, 0.1)
        p = self._params
        result = {
            "A (constant)": np.full_like(ts, p["A"]),
            "B\u00b7log\u2081\u2080(t)": p["B"] * np.log10(ts),
        }
        for i in range(self._n_log):
            suffix = str(i + 1) if self._n_log > 1 else ""
            d = self._log_damps[i]
            C = p[f"C_log{suffix}"]; W = p[f"W_log{suffix}"]; PHI = p[f"PHI_log{suffix}"]
            name = f"log osc {i+1} ({'entropy damped' if d == 'd' else 'undamped'})"
            if d == "d":
                w = p[f"w_log{suffix}"]
                result[name] = C * self.entropy_env(ts, w) * np.cos(W * np.log(ts) + PHI)
            else:
                result[name] = C * np.cos(W * np.log(ts) + PHI)
        for i in range(self._n_cal):
            suffix = str(i + 1) if self._n_cal > 1 else ""
            d = self._cal_damps[i]
            C = p[f"C_cal{suffix}"]; W = p[f"W_cal{suffix}"]; PHI = p[f"PHI_cal{suffix}"]
            name = f"cal osc {i+1} ({'entropy damped' if d == 'd' else 'undamped'})"
            if d == "d":
                w = p[f"w_cal{suffix}"]
                result[name] = C * self.entropy_env(ts, w) * np.cos(W * ts + PHI)
            else:
                result[name] = C * np.cos(W * ts + PHI)
        return result

    def _build_colors(self):
        """Teal-cyan palette -- distinct from HybPPL's gray-blue."""
        self.colors = {}
        n = len(self.quantiles)
        for i, q in enumerate(self.quantiles):
            frac = i / max(n - 1, 1)
            r = int(20 + 60 * frac)      # 20 -> 80
            g = int(140 + 50 * frac)     # 140 -> 190
            b = int(140 + 40 * frac)     # 140 -> 180
            self.colors[q] = f"#{r:02x}{g:02x}{b:02x}"


# ── HybPPL config params (auto-generated) ──
_HYBPPL_CONFIG_PARAMS = {
    "cfg_0_0": {"n_log": 0, "n_cal": 0, "log_damps": [], "cal_damps": [], "params": {"A": -1.151266, "B": 5.045307}, "r2": 0.963473, "sigma": 0.292899},
    "cfg_0_1d": {"n_log": 0, "n_cal": 1, "log_damps": [], "cal_damps": ['d'], "params": {"A": -1.213054, "B": 5.110911, "C_cal": 0.277319, "W_cal": 1.766256, "PHI_cal": -2.286715, "D_cal": 0.002215}, "r2": 0.979819, "sigma": 0.217715},
    "cfg_0_1u": {"n_log": 0, "n_cal": 1, "log_damps": [], "cal_damps": ['u'], "params": {"A": -1.212697, "B": 5.110538, "C_cal": 0.276084, "W_cal": 1.766147, "PHI_cal": -2.285706}, "r2": 0.979819, "sigma": 0.217715},
    "cfg_0_2dd": {"n_log": 0, "n_cal": 2, "log_damps": [], "cal_damps": ['d', 'd'], "params": {"A": -1.043761, "B": 4.936981, "C_cal1": 0.737785, "W_cal1": 1.720741, "PHI_cal1": -1.805545, "D_cal1": 0.432847, "C_cal2": 1.358356, "W_cal2": 3.073103, "PHI_cal2": -0.635578, "D_cal2": 1.547164}, "r2": 0.987216, "sigma": 0.173276},
    "cfg_0_2du": {"n_log": 0, "n_cal": 2, "log_damps": [], "cal_damps": ['d', 'u'], "params": {"A": -1.090846, "B": 4.982212, "C_cal1": 0.740770, "W_cal1": 3.052530, "PHI_cal1": -0.363445, "D_cal1": 1.048461, "C_cal2": 0.297569, "W_cal2": 1.730509, "PHI_cal2": -1.906071}, "r2": 0.986164, "sigma": 0.180270},
    "cfg_0_2uu": {"n_log": 0, "n_cal": 2, "log_damps": [], "cal_damps": ['u', 'u'], "params": {"A": -1.191400, "B": 5.088347, "C_cal1": 0.279430, "W_cal1": 1.763129, "PHI_cal1": -2.224057, "C_cal2": 0.127285, "W_cal2": 3.107834, "PHI_cal2": -0.670672}, "r2": 0.983251, "sigma": 0.198341},
    "cfg_1d_0": {"n_log": 1, "n_cal": 0, "log_damps": ['d'], "cal_damps": [], "params": {"A": -1.136276, "B": 5.051130, "C_log": 0.728245, "W_log": 7.471208, "PHI_log": 1.465810, "D_log": 0.595278}, "r2": 0.978667, "sigma": 0.223839},
    "cfg_1d_1d": {"n_log": 1, "n_cal": 1, "log_damps": ['d'], "cal_damps": ['d'], "params": {"A": -1.151212, "B": 5.058146, "C_log": 0.691424, "W_log": 7.435552, "PHI_log": 1.443424, "D_log": 0.712189, "C_cal": 0.230668, "W_cal": 1.733487, "PHI_cal": -1.934064, "D_cal": 0.000000}, "r2": 0.989295, "sigma": 0.158561},
    "cfg_1d_1u": {"n_log": 1, "n_cal": 1, "log_damps": ['d'], "cal_damps": ['u'], "params": {"A": -1.151212, "B": 5.058146, "C_log": 0.691425, "W_log": 7.435552, "PHI_log": 1.443425, "D_log": 0.712190, "C_cal": 0.230668, "W_cal": 1.733487, "PHI_cal": -1.934063}, "r2": 0.989295, "sigma": 0.158561},
    "cfg_1d_2dd": {"n_log": 1, "n_cal": 2, "log_damps": ['d'], "cal_damps": ['d', 'd'], "params": {"A": -1.136676, "B": 5.046854, "C_log": 0.809528, "W_log": 7.363424, "PHI_log": 1.720318, "D_log": 0.781537, "C_cal1": 0.229298, "W_cal1": 1.748467, "PHI_cal1": -2.113028, "D_cal1": 0.000000, "C_cal2": 0.219649, "W_cal2": 3.289558, "PHI_cal2": -2.516502, "D_cal2": 0.346040}, "r2": 0.991485, "sigma": 0.141420},
    "cfg_1d_2du": {"n_log": 1, "n_cal": 2, "log_damps": ['d'], "cal_damps": ['d', 'u'], "params": {"A": -1.123005, "B": 5.027976, "C_log": 0.894828, "W_log": 7.548530, "PHI_log": 1.240439, "D_log": 0.861391, "C_cal1": 0.578649, "W_cal1": 10.000000, "PHI_cal1": -0.603882, "D_cal1": 1.467972, "C_cal2": 0.233085, "W_cal2": 1.724889, "PHI_cal2": -1.824983}, "r2": 0.991205, "sigma": 0.143723},
    "cfg_1d_2uu": {"n_log": 1, "n_cal": 2, "log_damps": ['d'], "cal_damps": ['u', 'u'], "params": {"A": -1.148713, "B": 5.059806, "C_log": 0.769366, "W_log": 7.417911, "PHI_log": 1.589607, "D_log": 0.760611, "C_cal1": 0.226195, "W_cal1": 1.744830, "PHI_cal1": -2.065457, "C_cal2": 0.104349, "W_cal2": 3.304101, "PHI_cal2": -2.637026}, "r2": 0.991382, "sigma": 0.142270},
    "cfg_1u_0": {"n_log": 1, "n_cal": 0, "log_damps": ['u'], "cal_damps": [], "params": {"A": -1.208695, "B": 5.142448, "C_log": 0.229647, "W_log": 7.461864, "PHI_log": 1.512380}, "r2": 0.974795, "sigma": 0.243308},
    "cfg_1u_1d": {"n_log": 1, "n_cal": 1, "log_damps": ['u'], "cal_damps": ['d'], "params": {"A": -1.249924, "B": 5.178732, "C_log": 0.182666, "W_log": 7.468430, "PHI_log": 1.521962, "C_cal": 0.240251, "W_cal": 1.762710, "PHI_cal": -2.280680, "D_cal": 0.000000}, "r2": 0.986674, "sigma": 0.176914},
    "cfg_1u_1u": {"n_log": 1, "n_cal": 1, "log_damps": ['u'], "cal_damps": ['u'], "params": {"A": -1.249924, "B": 5.178732, "C_log": 0.182666, "W_log": 7.468429, "PHI_log": 1.521963, "C_cal": 0.240251, "W_cal": 1.762710, "PHI_cal": -2.280680}, "r2": 0.986674, "sigma": 0.176914},
    "cfg_1u_2dd": {"n_log": 1, "n_cal": 2, "log_damps": ['u'], "cal_damps": ['d', 'd'], "params": {"A": -0.991775, "B": 4.851578, "C_log": 0.156838, "W_log": 5.084025, "PHI_log": 0.137125, "C_cal1": 1.019386, "W_cal1": 1.725703, "PHI_cal1": -1.952267, "D_cal1": 0.585013, "C_cal2": 1.957099, "W_cal2": 3.059536, "PHI_cal2": -0.625620, "D_cal2": 1.829781}, "r2": 0.990536, "sigma": 0.149089},
    "cfg_1u_2du": {"n_log": 1, "n_cal": 2, "log_damps": ['u'], "cal_damps": ['d', 'u'], "params": {"A": -1.120718, "B": 5.023391, "C_log": 0.146911, "W_log": 6.868758, "PHI_log": 2.549363, "C_cal1": 0.549087, "W_cal1": 3.090312, "PHI_cal1": -0.749458, "D_cal1": 0.880105, "C_cal2": 0.266241, "W_cal2": 1.729695, "PHI_cal2": -1.953098}, "r2": 0.990064, "sigma": 0.152764},
    "cfg_1u_2uu": {"n_log": 1, "n_cal": 2, "log_damps": ['u'], "cal_damps": ['u', 'u'], "params": {"A": -1.225812, "B": 5.150213, "C_log": 0.169671, "W_log": 7.342145, "PHI_log": 1.768895, "C_cal1": 0.245774, "W_cal1": 1.759871, "PHI_cal1": -2.233875, "C_cal2": 0.107206, "W_cal2": 3.136142, "PHI_cal2": -1.011725}, "r2": 0.989017, "sigma": 0.160612},
    "cfg_2dd_0": {"n_log": 2, "n_cal": 0, "log_damps": ['d', 'd'], "cal_damps": [], "params": {"A": -1.105359, "B": 4.982551, "C_log1": 0.554311, "W_log1": 7.011554, "PHI_log1": 2.024578, "D_log1": 0.328349, "C_log2": 0.180026, "W_log2": 9.676489, "PHI_log2": -1.505118, "D_log2": 0.010000}, "r2": 0.983051, "sigma": 0.199516},
    "cfg_2dd_1d": {"n_log": 2, "n_cal": 1, "log_damps": ['d', 'd'], "cal_damps": ['d'], "params": {"A": -1.122443, "B": 5.028388, "C_log1": 0.771823, "W_log1": 7.511846, "PHI_log1": 1.270202, "D_log1": 0.784741, "C_log2": 0.420054, "W_log2": 15.989165, "PHI_log2": 1.895993, "D_log2": 1.045985, "C_cal": 0.249390, "W_cal": 1.721001, "PHI_cal": -1.768618, "D_cal": 0.000000}, "r2": 0.991117, "sigma": 0.144439},
    "cfg_2dd_1u": {"n_log": 2, "n_cal": 1, "log_damps": ['d', 'd'], "cal_damps": ['u'], "params": {"A": -1.122443, "B": 5.028389, "C_log1": 0.771822, "W_log1": 7.511846, "PHI_log1": 1.270202, "D_log1": 0.784741, "C_log2": 0.420054, "W_log2": 15.989165, "PHI_log2": 1.895993, "D_log2": 1.045986, "C_cal": 0.249390, "W_cal": 1.721001, "PHI_cal": -1.768618}, "r2": 0.991117, "sigma": 0.144439},
    "cfg_2dd_2dd": {"n_log": 2, "n_cal": 2, "log_damps": ['d', 'd'], "cal_damps": ['d', 'd'], "params": {"A": -1.106682, "B": 5.015835, "C_log1": 1.064469, "W_log1": 7.360585, "PHI_log1": 1.777537, "D_log1": 0.917787, "C_log2": 0.467574, "W_log2": 13.313552, "PHI_log2": -2.982222, "D_log2": 1.375526, "C_cal1": 0.424525, "W_cal1": 3.302772, "PHI_cal1": -2.593936, "D_cal1": 0.617186, "C_cal2": 0.232351, "W_cal2": 1.746616, "PHI_cal2": -2.089116, "D_cal2": 0.020582}, "r2": 0.992787, "sigma": 0.130156},
    "cfg_2dd_2du": {"n_log": 2, "n_cal": 2, "log_damps": ['d', 'd'], "cal_damps": ['d', 'u'], "params": {"A": -1.117629, "B": 5.018345, "C_log1": 0.892945, "W_log1": 7.504326, "PHI_log1": 1.281420, "D_log1": 0.865617, "C_log2": 0.091518, "W_log2": 36.919626, "PHI_log2": 2.481912, "D_log2": 0.010000, "C_cal1": 0.524482, "W_cal1": 9.832749, "PHI_cal1": -0.354039, "D_cal1": 1.356690, "C_cal2": 0.245298, "W_cal2": 1.725052, "PHI_cal2": -1.819503}, "r2": 0.992856, "sigma": 0.129537},
    "cfg_2dd_2uu": {"n_log": 2, "n_cal": 2, "log_damps": ['d', 'd'], "cal_damps": ['u', 'u'], "params": {"A": -1.127367, "B": 5.038356, "C_log1": 0.920930, "W_log1": 7.547611, "PHI_log1": 1.311097, "D_log1": 0.854905, "C_log2": 0.465909, "W_log2": 16.299465, "PHI_log2": 1.858719, "D_log2": 1.285082, "C_cal1": 0.231308, "W_cal1": 1.733183, "PHI_cal1": -1.894997, "C_cal2": 0.099326, "W_cal2": 3.384362, "PHI_cal2": 2.800574}, "r2": 0.992800, "sigma": 0.130043},
    "cfg_2du_0": {"n_log": 2, "n_cal": 0, "log_damps": ['d', 'u'], "cal_damps": [], "params": {"A": -1.121844, "B": 5.023405, "C_log1": 0.697473, "W_log1": 7.337095, "PHI_log1": 1.627168, "D_log1": 0.549819, "C_log2": 0.170771, "W_log2": 20.968302, "PHI_log2": -1.263567}, "r2": 0.984578, "sigma": 0.190317},
    "cfg_2du_1d": {"n_log": 2, "n_cal": 1, "log_damps": ['d', 'u'], "cal_damps": ['d'], "params": {"A": -1.179957, "B": 5.073106, "C_log1": 0.173209, "W_log1": 8.629860, "PHI_log1": 0.834053, "D_log1": 0.010000, "C_log2": 0.252548, "W_log2": 7.155964, "PHI_log2": 1.586750, "C_cal": 0.206022, "W_cal": 1.778025, "PHI_cal": -2.504598, "D_cal": 0.000000}, "r2": 0.989667, "sigma": 0.155782},
    "cfg_2du_1u": {"n_log": 2, "n_cal": 1, "log_damps": ['d', 'u'], "cal_damps": ['u'], "params": {"A": -1.142957, "B": 5.045489, "C_log1": 0.693073, "W_log1": 7.412636, "PHI_log1": 1.448937, "D_log1": 0.717446, "C_log2": 0.093441, "W_log2": 37.107755, "PHI_log2": 2.018450, "C_cal": 0.243660, "W_cal": 1.733603, "PHI_cal": -1.924887}, "r2": 0.991131, "sigma": 0.144327},
    "cfg_2du_2dd": {"n_log": 2, "n_cal": 2, "log_damps": ['d', 'u'], "cal_damps": ['d', 'd'], "params": {"A": -1.111073, "B": 5.012619, "C_log1": 0.860939, "W_log1": 7.557037, "PHI_log1": 1.187374, "D_log1": 0.845782, "C_log2": 0.084564, "W_log2": 36.990880, "PHI_log2": 2.294524, "C_cal1": 0.247431, "W_cal1": 1.724740, "PHI_cal1": -1.813169, "D_cal1": 0.000000, "C_cal2": 0.525572, "W_cal2": 10.313340, "PHI_cal2": -1.309711, "D_cal2": 1.321646}, "r2": 0.992994, "sigma": 0.128277},
    "cfg_2du_2du": {"n_log": 2, "n_cal": 2, "log_damps": ['d', 'u'], "cal_damps": ['d', 'u'], "params": {"A": -1.136413, "B": 5.042181, "C_log1": 0.787297, "W_log1": 7.392151, "PHI_log1": 1.561798, "D_log1": 0.778166, "C_log2": 0.074248, "W_log2": 36.883838, "PHI_log2": 2.259418, "C_cal1": 0.236462, "W_cal1": 1.732660, "PHI_cal1": -1.950923, "D_cal1": 0.000000, "C_cal2": 0.087254, "W_cal2": 3.352277, "PHI_cal2": -2.887958}, "r2": 0.992409, "sigma": 0.133522},
    "cfg_2du_2uu": {"n_log": 2, "n_cal": 2, "log_damps": ['d', 'u'], "cal_damps": ['u', 'u'], "params": {"A": -1.136413, "B": 5.042181, "C_log1": 0.787296, "W_log1": 7.392150, "PHI_log1": 1.561800, "D_log1": 0.778166, "C_log2": 0.074248, "W_log2": 36.883839, "PHI_log2": 2.259414, "C_cal1": 0.236462, "W_cal1": 1.732660, "PHI_cal1": -1.950922, "C_cal2": 0.087254, "W_cal2": 3.352277, "PHI_cal2": -2.887953}, "r2": 0.992409, "sigma": 0.133522},
    "cfg_2uu_0": {"n_log": 2, "n_cal": 0, "log_damps": ['u', 'u'], "cal_damps": [], "params": {"A": -1.106057, "B": 4.973464, "C_log1": 0.310369, "W_log1": 6.844443, "PHI_log1": 2.182170, "C_log2": 0.220488, "W_log2": 9.117046, "PHI_log2": -0.445617}, "r2": 0.982633, "sigma": 0.201964},
    "cfg_2uu_1d": {"n_log": 2, "n_cal": 1, "log_damps": ['u', 'u'], "cal_damps": ['d'], "params": {"A": -1.247078, "B": 5.173102, "C_log1": 0.185499, "W_log1": 7.404768, "PHI_log1": 1.595071, "C_log2": 0.089236, "W_log2": 20.292534, "PHI_log2": -0.452600, "C_cal": 0.221020, "W_cal": 1.796348, "PHI_cal": -2.417057, "D_cal": 0.000000}, "r2": 0.987729, "sigma": 0.169768},
    "cfg_2uu_1u": {"n_log": 2, "n_cal": 1, "log_damps": ['u', 'u'], "cal_damps": ['u'], "params": {"A": -1.179685, "B": 5.072785, "C_log1": 0.170516, "W_log1": 8.629107, "PHI_log1": 0.845301, "C_log2": 0.254396, "W_log2": 7.162070, "PHI_log2": 1.576071, "C_cal": 0.205986, "W_cal": 1.777759, "PHI_cal": -2.501561}, "r2": 0.989669, "sigma": 0.155772},
    "cfg_2uu_2dd": {"n_log": 2, "n_cal": 2, "log_damps": ['u', 'u'], "cal_damps": ['d', 'd'], "params": {"A": -0.996729, "B": 4.854453, "C_log1": 0.160526, "W_log1": 5.171204, "PHI_log1": -0.042589, "C_log2": 0.093803, "W_log2": 37.162455, "PHI_log2": 1.984307, "C_cal1": 0.896432, "W_cal1": 1.730073, "PHI_cal1": -1.982809, "D_cal1": 0.503398, "C_cal2": 1.793894, "W_cal2": 2.989406, "PHI_cal2": -0.489553, "D_cal2": 1.753345}, "r2": 0.992237, "sigma": 0.135028},
    "cfg_2uu_2du": {"n_log": 2, "n_cal": 2, "log_damps": ['u', 'u'], "cal_damps": ['d', 'u'], "params": {"A": -1.167500, "B": 5.060876, "C_log1": 0.282164, "W_log1": 7.094909, "PHI_log1": 1.651485, "C_log2": 0.211309, "W_log2": 8.397932, "PHI_log2": 1.328480, "C_cal1": 0.202843, "W_cal1": 1.794284, "PHI_cal1": -2.677063, "D_cal1": 0.000000, "C_cal2": 0.108634, "W_cal2": 3.304554, "PHI_cal2": -2.674516}, "r2": 0.991885, "sigma": 0.138058},
    "cfg_2uu_2uu": {"n_log": 2, "n_cal": 2, "log_damps": ['u', 'u'], "cal_damps": ['u', 'u'], "params": {"A": -1.167500, "B": 5.060876, "C_log1": 0.282164, "W_log1": 7.094909, "PHI_log1": 1.651485, "C_log2": 0.211309, "W_log2": 8.397932, "PHI_log2": 1.328480, "C_cal1": 0.202842, "W_cal1": 1.794284, "PHI_cal1": -2.677064, "C_cal2": 0.108634, "W_cal2": 3.304554, "PHI_cal2": -2.674515}, "r2": 0.991885, "sigma": 0.138058},
}

class HybPPLConfigModel(_ShrinkingBandsMixin):
    """Generic HybPPL config model -- loads pre-fitted params for any config.

    Config key format: cfg_{log_spec}_{cal_spec}
    where spec = "0" or "{count}{damps}" e.g. "2du" = 2 freqs, first damped,
    second undamped.

    Model: log10(price) = A + B*log10(t) + sum(log_osc_i) + sum(cal_osc_i)
    where:
      damped log:   C * t^(-D) * cos(W * ln(t) + PHI)
      undamped log: C * cos(W * ln(t) + PHI)
      damped cal:   C * t^(-D) * cos(W * t + PHI)
      undamped cal: C * cos(W * t + PHI)
    """
    quantized = True

    def __init__(self, config_key, price_years, price_prices, quantiles):
        cfg = _HYBPPL_CONFIG_PARAMS.get(config_key)
        if cfg is None:
            raise ValueError(f"Unknown HybPPL config: {config_key}")
        self._config_key = config_key
        self._cfg = cfg
        self._params = cfg["params"]
        self._sigma = cfg["sigma"]
        self._n_log = cfg["n_log"]
        self._n_cal = cfg["n_cal"]
        self._log_damps = cfg["log_damps"]
        self._cal_damps = cfg["cal_damps"]
        self.r2 = cfg["r2"]

        # Readable names
        self.name = config_key
        self.short_name = config_key
        spec = config_key.replace("cfg_", "")
        self.legend_name = spec.upper()
        self.dash_style = "solid"

        # Build shrinking quantile bands from residuals
        mask = price_years >= T_MIN
        t_fit = price_years[mask]
        lp_fit = np.log10(price_prices[mask])
        residuals = lp_fit - self._model_log10(t_fit)
        self._init_shrinking_bands(t_fit, residuals, quantiles)
        self._build_colors()

    def _model_log10(self, t):
        """Evaluate the model at time t using stored params."""
        t = np.asarray(t, float)
        ts = np.maximum(t, 0.1)
        p = self._params
        result = p["A"] + p["B"] * np.log10(ts)

        # Log-periodic terms
        for i in range(self._n_log):
            suffix = str(i + 1) if self._n_log > 1 else ""
            C = p[f"C_log{suffix}"]
            W = p[f"W_log{suffix}"]
            PHI = p[f"PHI_log{suffix}"]
            if self._log_damps[i] == "d":
                D = p[f"D_log{suffix}"]
                result = result + C * ts**(-D) * np.cos(W * np.log(ts) + PHI)
            else:
                result = result + C * np.cos(W * np.log(ts) + PHI)

        # Calendar terms
        for i in range(self._n_cal):
            suffix = str(i + 1) if self._n_cal > 1 else ""
            C = p[f"C_cal{suffix}"]
            W = p[f"W_cal{suffix}"]
            PHI = p[f"PHI_cal{suffix}"]
            if self._cal_damps[i] == "d":
                D = p[f"D_cal{suffix}"]
                result = result + C * ts**(-D) * np.cos(W * ts + PHI)
            else:
                result = result + C * np.cos(W * ts + PHI)

        return result

    # price_at, interp_price, find_percentile inherited from _ShrinkingBandsMixin

    @property
    def component_names(self):
        names = ["A (constant)", "B\u00b7log\u2081\u2080(t)"]
        for i in range(self._n_log):
            d = self._log_damps[i]
            names.append(f"log osc {i+1} ({'damped' if d == 'd' else 'undamped'})")
        for i in range(self._n_cal):
            d = self._cal_damps[i]
            names.append(f"cal osc {i+1} ({'damped' if d == 'd' else 'undamped'})")
        return names

    @property
    def formula_log10_latex(self):
        parts = [r"A + B \log_{10}(t)"]
        for i in range(self._n_log):
            d = self._log_damps[i]
            idx = i + 1
            if d == "d":
                parts.append(rf"C_{{l{idx}}} t^{{-D_{{l{idx}}}}} \cos(\omega_{{l{idx}}} \ln t + \varphi_{{l{idx}}})")
            else:
                parts.append(rf"C_{{l{idx}}} \cos(\omega_{{l{idx}}} \ln t + \varphi_{{l{idx}}})")
        for i in range(self._n_cal):
            d = self._cal_damps[i]
            idx = i + 1
            if d == "d":
                parts.append(rf"C_{{c{idx}}} t^{{-D_{{c{idx}}}}} \cos(\omega_{{c{idx}}} t + \varphi_{{c{idx}}})")
            else:
                parts.append(rf"C_{{c{idx}}} \cos(\omega_{{c{idx}}} t + \varphi_{{c{idx}}})")
        return " + ".join(parts)

    @property
    def formula_product_latex(self):
        return None  # too complex for product form

    @property
    def component_details(self):
        det = {
            "A (constant)": ("A", [("A", "A")]),
            "B\u00b7log\u2081\u2080(t)": ("B\u00b7log\u2081\u2080(t)", [("B", "B")]),
        }
        for i in range(self._n_log):
            d = self._log_damps[i]
            name = f"log osc {i+1} ({'damped' if d == 'd' else 'undamped'})"
            if d == "d":
                det[name] = (
                    f"C\u00b7t^(\u2212D)\u00b7cos(\u03c9\u00b7ln(t)+\u03c6)",
                    [],
                )
            else:
                det[name] = ("C\u00b7cos(\u03c9\u00b7ln(t)+\u03c6)", [])
        for i in range(self._n_cal):
            d = self._cal_damps[i]
            name = f"cal osc {i+1} ({'damped' if d == 'd' else 'undamped'})"
            if d == "d":
                det[name] = (
                    f"C\u00b7t^(\u2212D)\u00b7cos(\u03c9\u00b7t+\u03c6)",
                    [],
                )
            else:
                det[name] = ("C\u00b7cos(\u03c9\u00b7t+\u03c6)", [])
        return det

    def components(self, t):
        """Decompose into individual additive terms."""
        t = np.asarray(t, float)
        ts = np.maximum(t, 0.1)
        p = self._params
        result = {
            "A (constant)": np.full_like(ts, p["A"]),
            "B\u00b7log\u2081\u2080(t)": p["B"] * np.log10(ts),
        }
        for i in range(self._n_log):
            suffix = str(i + 1) if self._n_log > 1 else ""
            d = self._log_damps[i]
            C = p[f"C_log{suffix}"]; W = p[f"W_log{suffix}"]; PHI = p[f"PHI_log{suffix}"]
            name = f"log osc {i+1} ({'damped' if d == 'd' else 'undamped'})"
            if d == "d":
                D = p[f"D_log{suffix}"]
                result[name] = C * ts**(-D) * np.cos(W * np.log(ts) + PHI)
            else:
                result[name] = C * np.cos(W * np.log(ts) + PHI)
        for i in range(self._n_cal):
            suffix = str(i + 1) if self._n_cal > 1 else ""
            d = self._cal_damps[i]
            C = p[f"C_cal{suffix}"]; W = p[f"W_cal{suffix}"]; PHI = p[f"PHI_cal{suffix}"]
            name = f"cal osc {i+1} ({'damped' if d == 'd' else 'undamped'})"
            if d == "d":
                D = p[f"D_cal{suffix}"]
                result[name] = C * ts**(-D) * np.cos(W * ts + PHI)
            else:
                result[name] = C * np.cos(W * ts + PHI)
        return result

    def _build_colors(self):
        """Neutral gray-blue palette -- distinct from other model families."""
        self.colors = {}
        n = len(self.quantiles)
        for i, q in enumerate(self.quantiles):
            frac = i / max(n - 1, 1)
            r = int(70 + 80 * frac)
            g = int(100 + 60 * frac)
            b = int(140 + 50 * frac)
            self.colors[q] = f"#{r:02x}{g:02x}{b:02x}"


