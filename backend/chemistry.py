"""The identical structure-only representation is used in training and inference."""

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Crippen, Descriptors, Lipinski, rdFingerprintGenerator, rdMolDescriptors
from rdkit.Chem.Draw import rdMolDraw2D

RDLogger.DisableLog("rdApp.error")
HARTREE_TO_EV = 27.211386245988
DESCRIPTORS = [
    "Heavy atoms", "Carbon", "Nitrogen", "Oxygen", "Fluorine", "Molecular weight",
    "Rings", "Aromatic rings", "Double bonds", "Triple bonds", "Rotatable bonds",
    "H-bond donors", "H-bond acceptors", "Polar surface area", "LogP", "Fraction sp3",
]
FP_SIZE = 128
FEATURES = DESCRIPTORS + [f"Morgan bit {i}" for i in range(FP_SIZE)]
MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=FP_SIZE)


def parse_smiles(smiles):
    params = Chem.SmilesParserParams()
    params.parseName = False
    params.allowCXSMILES = False
    mol = Chem.MolFromSmiles(smiles, params) if smiles and len(smiles) <= 250 else None
    if mol is None or not mol.GetNumHeavyAtoms():
        raise ValueError("Enter a valid SMILES string containing at least one heavy atom.")
    if len(Chem.GetMolFrags(mol)) != 1:
        raise ValueError("Provide a single connected molecule.")
    if any(atom.GetAtomicNum() not in {1, 6, 7, 8, 9} for atom in mol.GetAtoms()):
        raise ValueError("This QM9 model supports molecules made of C, H, N, O and F.")
    if any(atom.GetFormalCharge() or atom.GetNumRadicalElectrons() or atom.GetIsotope()
           for atom in mol.GetAtoms()):
        raise ValueError("Provide a neutral, closed-shell molecule without isotope labels.")
    return mol


def describe(mol):
    elements = [atom.GetAtomicNum() for atom in mol.GetAtoms()]
    bonds = [bond.GetBondType() for bond in mol.GetBonds()]
    return [
        mol.GetNumHeavyAtoms(), elements.count(6), elements.count(7), elements.count(8),
        elements.count(9), Descriptors.MolWt(mol), rdMolDescriptors.CalcNumRings(mol),
        rdMolDescriptors.CalcNumAromaticRings(mol), bonds.count(Chem.BondType.DOUBLE),
        bonds.count(Chem.BondType.TRIPLE), Lipinski.NumRotatableBonds(mol),
        Lipinski.NumHDonors(mol), Lipinski.NumHAcceptors(mol), rdMolDescriptors.CalcTPSA(mol),
        Crippen.MolLogP(mol), rdMolDescriptors.CalcFractionCSP3(mol),
    ]


def vector(mol):
    return np.asarray([*describe(mol), *MORGAN.GetFingerprintAsNumPy(mol)], dtype=np.float32)


def structure_info(mol):
    return Chem.MolToSmiles(mol), rdMolDescriptors.CalcMolFormula(mol)


def drawing(mol):
    drawer = rdMolDraw2D.MolDraw2DSVG(370, 240)
    drawer.drawOptions().clearBackground = False
    drawer.DrawMolecule(mol)
    drawer.FinishDrawing()
    return drawer.GetDrawingText()


def geometry(mol):
    """Generate an illustrative conformer with a fixed RDKit seed."""
    molecule = Chem.AddHs(mol)
    parameters = AllChem.ETKDGv3()
    parameters.randomSeed = 42
    parameters.maxIterations = 80
    if AllChem.EmbedMolecule(molecule, parameters) != 0:
        raise ValueError("RDKit could not generate a 3D conformer for this molecule.")
    atoms = [{"element": atom.GetSymbol(), "position": list(position)}
             for atom, position in zip(molecule.GetAtoms(), molecule.GetConformer().GetPositions())]
    bonds = [[bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()] for bond in molecule.GetBonds()]
    return {"atoms": atoms, "bonds": bonds}
