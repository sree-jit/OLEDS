
#!/usr/bin/env python3
"""
OLED Molecular Modelling Workflow
=================================

Methods:
- Molecular conformer generation
- Molecular mechanics optimization
- DFT ground-state calculation
- TD-DFT excited-state calculation
- Frontier molecular orbital analysis

Software:
RDKit, ORCA, NumPy, Matplotlib

Example system:
Organic donor-acceptor emitter (user-defined SMILES)
"""

import re
import subprocess
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from rdkit import Chem
from rdkit.Chem import AllChem
from ase.io import read, write


# ==================================================
# 1. CONFIGURATION
# ==================================================

BASE_DIR = Path("output")
BASE_DIR.mkdir(exist_ok=True)

MOLECULE_NAME = "OLED_emitter"

# Example generic aromatic donor-acceptor molecule.
# Replace with the SMILES of your target OLED emitter.
SMILES = "c1ccccc1-c2ccc(-c3ccccc3)cc2"

CHARGE = 0
MULTIPLICITY = 1

ORCA = "orca"
NPROCS = 8

FUNCTIONAL = "B3LYP"
BASIS = "def2-TZVP"


# ==================================================
# 2. MOLECULAR STRUCTURE GENERATION
# ==================================================

def generate_molecule():

    mol = Chem.MolFromSmiles(SMILES)

    if mol is None:
        raise ValueError("Invalid molecular SMILES.")

    mol = Chem.AddHs(mol)

    params = AllChem.ETKDGv3()
    params.randomSeed = 42

    status = AllChem.EmbedMolecule(mol, params)

    if status != 0:
        raise RuntimeError("3D conformer generation failed.")

    result = AllChem.MMFFOptimizeMolecule(mol)

    if result != 0:
        print("Warning: MMFF optimization did not converge.")

    xyz_file = BASE_DIR / f"{MOLECULE_NAME}.xyz"

    write(str(xyz_file), read(
        str(xyz_file)
    )) if False else None

    conf = mol.GetConformer()

    with open(xyz_file, "w") as file:

        file.write(f"{mol.GetNumAtoms()}\n")
        file.write("OLED molecular geometry\n")

        for atom in mol.GetAtoms():

            pos = conf.GetAtomPosition(atom.GetIdx())

            file.write(
                f"{atom.GetSymbol():2s} "
                f"{pos.x:14.8f} "
                f"{pos.y:14.8f} "
                f"{pos.z:14.8f}\n"
            )

    print("Molecular structure generated:", xyz_file)

    return xyz_file


# ==================================================
# 3. GENERATE ORCA DFT INPUT
# ==================================================

def generate_dft_input(xyz_file):

    input_file = BASE_DIR / "oled_dft.inp"

    content = f"""
! {FUNCTIONAL} D4 {BASIS} TightSCF Opt

%pal
 nprocs {NPROCS}
end

%maxcore 4000

* xyzfile {CHARGE} {MULTIPLICITY} {xyz_file.name}
"""

    input_file.write_text(content)

    print("DFT input generated:", input_file)

    return input_file


# ==================================================
# 4. RUN ORCA CALCULATION
# ==================================================

def run_orca(input_file):

    output_file = input_file.with_suffix(".out")

    command = [
        ORCA,
        input_file.name
    ]

    print("Running ORCA:", input_file.name)

    with open(output_file, "w") as output:

        subprocess.run(
            command,
            stdout=output,
            stderr=subprocess.STDOUT,
            cwd=BASE_DIR,
            check=True
        )

    print("Calculation completed:", output_file)

    return output_file


# ==================================================
# 5. PREPARE TD-DFT INPUT
# ==================================================

def generate_tddft_input(optimized_xyz):

    input_file = BASE_DIR / "oled_tddft.inp"

    content = f"""
! {FUNCTIONAL} D4 {BASIS} TightSCF

%pal
 nprocs {NPROCS}
end

%maxcore 4000

%tddft
 nroots 15
 tprint 1
end

* xyzfile {CHARGE} {MULTIPLICITY} {optimized_xyz.name}
"""

    input_file.write_text(content)

    print("TD-DFT input generated:", input_file)

    return input_file


# ==================================================
# 6. EXTRACT ELECTRONIC PROPERTIES
# ==================================================

def analyze_orca_output(output_file):

    text = output_file.read_text(errors="ignore")

    result = {}

    # Ground-state total energy
    energies = re.findall(
        r"FINAL SINGLE POINT ENERGY\s+([-+]?\d+\.\d+)",
        text
    )

    if energies:
        result["Total energy (Eh)"] = float(energies[-1])

    # Excited-state energies
    states = re.findall(
        r"STATE\s+(\d+):\s+E=\s+([\d.]+)\s+au\s+([\d.]+)\s+eV",
        text
    )

    result["Excited states (eV)"] = [
        (int(state), float(energy))
        for state, au, energy in states
    ]

    # Frontier orbital energies
    homo_lumo = re.findall(
        r"^\s*(\d+)\s+[A-Za-z]+\s+"
        r"([-+]?\d+\.\d+)\s+"
        r"([-+]?\d+\.\d+)",
        text,
        re.MULTILINE
    )

    if homo_lumo:
        orbital_data = [
            (int(index), float(energy))
            for index, occupation, energy in homo_lumo
        ]

        occupied = [
            energy for index, energy in orbital_data
            if energy < 0
        ]

        virtual = [
            energy for index, energy in orbital_data
            if energy >= 0
        ]

        if occupied and virtual:
            homo = max(occupied)
            lumo = min(virtual)

            result["HOMO (Eh)"] = homo
            result["LUMO (Eh)"] = lumo
            result["HOMO-LUMO gap (eV)"] = (
                lumo - homo
            ) * 27.211386

    return result


# ==================================================
# 7. EXCITED STATE VISUALIZATION
# ==================================================

def plot_excited_states(results):

    states = results.get("Excited states (eV)", [])

    if not states:
        print("No excited-state energies detected.")
        return

    state_numbers = [x[0] for x in states]
    energies = [x[1] for x in states]

    plt.figure(figsize=(8, 5))

    plt.bar(state_numbers, energies)

    plt.xlabel("Excited State")
    plt.ylabel("Excitation Energy (eV)")

    plt.title("OLED Excited-State Energy Distribution")

    plt.tight_layout()

    plt.savefig(
        BASE_DIR / "excited_state_energies.png",
        dpi=300
    )

    plt.show()


# ==================================================
# 8. MAIN WORKFLOW
# ==================================================

def main():

    print("=" * 55)
    print("OLED COMPUTATIONAL MODELLING")
    print("=" * 55)

    xyz_file = generate_molecule()

    dft_input = generate_dft_input(xyz_file)

    run_orca(dft_input)

    optimized_xyz = BASE_DIR / "oled_dft.xyz"

    if not optimized_xyz.exists():
        raise FileNotFoundError(
            "Optimized geometry not found. "
            "Check ORCA optimization output."
        )

    tddft_input = generate_tddft_input(optimized_xyz)

    tddft_output = run_orca(tddft_input)

    results = analyze_orca_output(tddft_output)

    print("\nOLED ELECTRONIC PROPERTIES")

    for key, value in results.items():
        print(f"{key}: {value}")

    plot_excited_states(results)

    print("\nOLED modelling workflow completed.")


if __name__ == "__main__":
    main()
