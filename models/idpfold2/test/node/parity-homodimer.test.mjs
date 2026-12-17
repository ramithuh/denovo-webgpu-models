// IDPFold2 single-step parity on the abeta40 homodimer (2 x 40): chain breaks and the
// between-chain relative-position code.
import { parityTests } from './idpfold2-parity.mjs';

parityTests('homodimer', { steps: [0, 100], forcedSteps: [0, 199] });
