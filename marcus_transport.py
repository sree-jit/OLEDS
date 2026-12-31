
#!/usr/bin/env python3
"""
Marcus Charge Transfer Model for OLED Materials

Calculates electron/hole transfer rates using
the non-adiabatic Marcus expression.
"""

import numpy as np

# Physical constants
KB = 1.380649e-23       # J/K
HBAR = 1.054571817e-34  # J s
EV = 1.602176634e-19    # J/eV


def marcus_rate(
    reorganization_energy,
    electronic_coupling,
    driving_force=0.0,
    temperature=300
):
    """
    Parameters:
    reorganization_energy: eV
    electronic_coupling: eV
    driving_force: eV
    temperature: K

    Returns:
    Transfer rate in s^-1
    """

    lam = reorganization_energy * EV
    coupling = electronic_coupling * EV
    delta_g = driving_force * EV

    if lam <= 0 or temperature <= 0:
        raise ValueError("Lambda and temperature must be positive.")

    prefactor = (
        2 * np.pi / HBAR
    ) * coupling**2 / np.sqrt(
        4 * np.pi * lam * KB * temperature
    )

    exponential = np.exp(
        -((delta_g + lam)**2) /
        (4 * lam * KB * temperature)
    )

    return prefactor * exponential


if __name__ == "__main__":

    lambda_value = 0.25
    coupling_value = 0.010
    driving_force = 0.0

    rate = marcus_rate(
        lambda_value,
        coupling_value,
        driving_force
    )

    print("OLED Charge Transfer Analysis")
    print("-----------------------------")
    print(f"Reorganization energy: {lambda_value} eV")
    print(f"Electronic coupling: {coupling_value} eV")
    print(f"Transfer rate: {rate:.5e} s^-1")
