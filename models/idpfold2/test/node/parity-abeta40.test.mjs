// IDPFold2 single-step parity on abeta40 (monomer, L = 40) at the three recorded steps.
import { parityTests } from './idpfold2-parity.mjs';

parityTests('abeta40', { steps: [0, 100, 199], forcedSteps: [0, 100, 199] });
