import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit import DataStructs

class DrugFeaturizer:
    def __init__(self, radius=2, n_bits=1024):
        self.radius = radius
        self.n_bits = n_bits

    def smiles_to_fp(self, smiles):
        """Converts SMILES to ECFP4 fingerprint."""
        try:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                return np.zeros((self.n_bits,))
            fp = AllChem.GetMorganFingerprintAsBitVect(mol, self.radius, nBits=self.n_bits)
            arr = np.zeros((0,))
            DataStructs.ConvertToNumpyArray(fp, arr)
            return arr
        except Exception as e:
            print(f"Error featurizing SMILES {smiles}: {e}")
            return np.zeros((self.n_bits,))

    def featurize(self, smiles_list):
        fps = [self.smiles_to_fp(s) for s in smiles_list]
        return np.stack(fps)

class ProteinFeaturizer:
    def __init__(self):
        self.amino_acids = 'ACDEFGHIKLMNPQRSTVWY'

    def sequence_to_aac(self, sequence):
        """Calculates Amino Acid Composition (AAC) feature."""
        # Clean sequence
        sequence = ''.join([c for c in sequence.upper() if c in self.amino_acids])
        if not sequence:
            return np.zeros((len(self.amino_acids),))
        
        counts = [sequence.count(aa) for aa in self.amino_acids]
        composition = np.array(counts) / len(sequence)
        return composition

    def featurize(self, sequence_list):
        feats = [self.sequence_to_aac(s) for s in sequence_list]
        return np.stack(feats)

if __name__ == "__main__":
    # Test featurizers
    df_feat = DrugFeaturizer()
    smiles = "CC(=O)OC1=CC=CC=C1C(=O)O" # Aspirin
    fp = df_feat.smiles_to_fp(smiles)
    print(f"Drug FP shape: {fp.shape}, Sum: {fp.sum()}")

    pf_feat = ProteinFeaturizer()
    seq = "MAAAVAAAVAAAV"
    aac = pf_feat.sequence_to_aac(seq)
    print(f"Protein AAC shape: {aac.shape}, Sum: {aac.sum()}")
